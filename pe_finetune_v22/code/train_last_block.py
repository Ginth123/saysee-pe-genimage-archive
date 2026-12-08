"""Real-only, teacher-anchored fine-tuning of PE's existing final visual block."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

B=Path('/root/saysee_pe_v7')
R=B/'pe_finetune_v22'
for path in [B/'code',B/'ref_expand_v20/code',B/'optimization_v13/code',B/'optimization_v18/code']:
    sys.path.insert(0,str(path))
from acquire import sha
from evaluate_fresh import load as load_fresh
from extract_fresh import crops,gpu_guard,load as load_pe
from train_evaluate import load_new
from trajectory_core import gaussian_step,group_split

TRAIN_PER_SOURCE=64
VALID_PER_SOURCE=16
DOWNSTREAM_PER_SOURCE=400
SEED=0
EPOCHS=4
LR=1e-6
ANCHOR_WEIGHT=100.0
MAX_VALIDATION_DRIFT=0.02


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def state(stage,**more):
    write(R/'runs/train_status.json',dict(stage=stage,pid=os.getpid(),
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more))


def select(rows):
    split=group_split(rows,SEED)
    trainset=set(int(i) for i in split['train'])
    validset=set(int(i) for i in split['threshold'])
    by_source={}
    for i,row in enumerate(rows):
        by_source.setdefault(row['source'],[]).append(i)
    if len(by_source)!=5:
        raise ValueError('Expected five genuine source partitions')
    selected=dict(finetune_train=[],finetune_validation=[],downstream=[])
    for source,members in sorted(by_source.items()):
        members.sort(key=lambda i:hashlib.sha256(('pe-finetune-v22/'+rows[i]['source_id']).encode()).hexdigest())
        train=[i for i in members if i in trainset][:TRAIN_PER_SOURCE]
        valid=[i for i in members if i in validset][:VALID_PER_SOURCE]
        used=set(train+valid)
        downstream=[i for i in members if i not in used][:DOWNSTREAM_PER_SOURCE]
        if len(train)!=TRAIN_PER_SOURCE or len(valid)!=VALID_PER_SOURCE or len(downstream)!=DOWNSTREAM_PER_SOURCE:
            raise ValueError('Insufficient genuine images: '+source)
        selected['finetune_train']+=train
        selected['finetune_validation']+=valid
        selected['downstream']+=downstream
    assert not set(selected['finetune_train']) & set(selected['finetune_validation'])
    assert not set(selected['finetune_train']) & set(selected['downstream'])
    assert not set(selected['finetune_validation']) & set(selected['downstream'])
    return selected


def physical_one(model,row,split_forward=True):
    gpu_guard()
    pixels=np.stack(crops(row))
    x=torch.from_numpy(pixels).permute(0,3,1,2).float().cuda()/255.
    embeddings=[]
    for stage in range(5):
        if stage:
            x=gaussian_step(x)
        if split_forward:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                hidden=model.visual.forward_features((x-.5)/.5,norm=False,layer_idx=-2)
            with torch.autocast('cuda',dtype=torch.float16):
                hidden=model.visual.transformer.resblocks[-1](hidden)
                hidden=model.visual.ln_post(hidden)
                pooled=model.visual._pool(hidden)
                projected=pooled@model.visual.proj
        else:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                projected=model.encode_image((x-.5)/.5,normalize=False)
        embeddings.append(F.normalize(projected.float(),dim=-1).mean(0))
    return torch.stack(embeddings)


def prediction_loss(physical,predictor,mu,sd,ymu,scale,den):
    z=physical.flip(0)
    xs=[]
    for stage in range(4):
        previous=z[stage]-z[stage-1] if stage else torch.zeros_like(z[0])
        onehot=F.one_hot(torch.tensor(stage,device=z.device),4).float()
        xs.append(torch.cat([z[0],z[stage],previous,onehot]))
    x=torch.stack(xs)
    predicted=predictor((x-mu)/sd)*scale+ymu
    residual=torch.diff(z,dim=0)-predicted
    return F.smooth_l1_loss(residual/den[:,None],torch.zeros_like(residual),beta=.5)


def validate(model,rows,baseline,indices,predictor,mu,sd,ymu,scale,den):
    losses=[]
    drifts=[]
    with torch.no_grad():
        for index in indices:
            student=physical_one(model,rows[index])
            teacher=torch.from_numpy(baseline[index]).float().cuda()
            losses.append(float(prediction_loss(student,predictor,mu,sd,ymu,scale,den)))
            drifts.append(float(torch.linalg.vector_norm(student-teacher,dim=-1).mean()))
    return float(np.mean(losses)),float(np.mean(drifts))


def main():
    os.nice(19)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    prerequisite=json.loads((B/'sigma_pilot_v21/runs/status.json').read_text())
    if prerequisite.get('stage')!='complete' or not prerequisite.get('complete'):
        raise RuntimeError('v20 and v21 must be complete before PE last-block pilot')
    rows=json.loads((B/'ref_expand_v20/runs/combined_real_manifest.json').read_text())
    oldrows=json.loads((B/'runs/real_manifest.json').read_text())
    newrows=json.loads((B/'ref_expand_v20/runs/new_real_manifest.json').read_text())
    if len(rows)!=24000 or rows!=oldrows+newrows:
        raise ValueError('Genuine reference identities changed')
    selected=select(rows)
    write(R/'runs/selection.json',dict(indices=selected,
          source_ids={name:[rows[i]['source_id'] for i in values] for name,values in selected.items()},
          real_manifest_sha256=sha(B/'ref_expand_v20/runs/combined_real_manifest.json'),
          test_labels_used=False))
    write(R/'runs/protocol.json',dict(predeclared_sigmas=[.8],
          trainable='Only existing final visual Transformer block of PE-Core-G14-448',
          frozen='First 49 visual blocks, PE pooling/projection and text tower; v20 real-only predictor used solely as a training objective',
          genuine_train=len(selected['finetune_train']),genuine_validation=len(selected['finetune_validation']),
          downstream_genuine=len(selected['downstream']),epochs=EPOCHS,learning_rate=LR,
          anchor_weight=ANCHOR_WEIGHT,max_validation_feature_drift=MAX_VALIDATION_DRIFT,
          selection='Lowest real-only validation blur-to-clear residual subject to drift bound',
          test_images_used_for_weights=0,generated_images_used_for_weights=0,
          original_PE_checkpoint_sha256='516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f'))
    state('loading_frozen_real_features',complete=False)
    baseline=np.concatenate([load_fresh('real'),load_new(newrows)])
    if baseline.shape!=(24000,5,1280):
        raise ValueError('Wrong baseline PE trajectory shape')
    training=selected['finetune_train']
    validation=selected['finetune_validation']
    reverse=baseline[np.array(training)][:,::-1]
    den=np.maximum(np.mean(np.abs(np.diff(reverse,axis=1)),axis=(0,2)),1e-6)
    package=joblib.load(B/'ref_expand_v20/results/seed0/models.joblib')
    predictor=package['model']
    state('loading_PE_and_predictor',complete=False)
    gpu_guard()
    pe=load_pe()
    pe.visual.cuda().eval().requires_grad_(False)
    last=pe.visual.transformer.resblocks[-1]
    last.requires_grad_(True)
    predictor.net.cuda().eval().requires_grad_(False)
    mu=torch.from_numpy(predictor.mu).float().cuda()
    sd=torch.from_numpy(predictor.sd).float().cuda()
    ymu=torch.from_numpy(predictor.ymu).float().cuda()
    scale=torch.from_numpy(predictor.scale).float().cuda()
    den=torch.from_numpy(den).float().cuda()
    first=training[0]
    initial=physical_one(pe,rows[first]).detach().cpu().numpy()
    direct=physical_one(pe,rows[first],split_forward=False).detach().cpu().numpy()
    split_error=float(np.max(np.abs(initial-direct)))
    cached_error=float(np.max(np.abs(direct-baseline[first])))
    write(R/'runs/initial_equivalence.json',dict(split_vs_full_max_abs=split_error,
          full_vs_cached_max_abs=cached_error))
    if split_error>2e-6 or cached_error>5e-4:
        raise ValueError('PE split/full/cached feature equivalence failed: '+str((split_error,cached_error)))
    baseline_loss,baseline_drift=validate(pe,rows,baseline,validation,predictor.net,mu,sd,ymu,scale,den)
    opt=torch.optim.AdamW(last.parameters(),lr=LR,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    best=baseline_loss
    best_epoch=0
    history=[dict(epoch=0,real_validation_loss=baseline_loss,mean_feature_drift=baseline_drift)]
    for epoch in range(1,EPOCHS+1):
        state('real_only_last_block_finetune',epoch=epoch,completed=0,total=len(training),complete=False)
        order=sorted(training,key=lambda i:hashlib.sha256((str(epoch)+'/'+rows[i]['source_id']).encode()).hexdigest())
        opt.zero_grad(set_to_none=True)
        for position,index in enumerate(order):
            student=physical_one(pe,rows[index])
            teacher=torch.from_numpy(baseline[index]).float().cuda()
            pred=prediction_loss(student,predictor.net,mu,sd,ymu,scale,den)
            anchor=torch.linalg.vector_norm(student-teacher,dim=-1).square().mean()
            loss=pred+ANCHOR_WEIGHT*anchor
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite real-only PE fine-tuning loss')
            scaler.scale(loss/4).backward()
            if (position+1)%4==0 or position+1==len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(last.parameters(),1.)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            if (position+1)%16==0:
                state('real_only_last_block_finetune',epoch=epoch,completed=position+1,total=len(training),complete=False)
        val_loss,drift=validate(pe,rows,baseline,validation,predictor.net,mu,sd,ymu,scale,den)
        history.append(dict(epoch=epoch,real_validation_loss=val_loss,mean_feature_drift=drift))
        if val_loss<best-1e-5 and drift<=MAX_VALIDATION_DRIFT:
            best=val_loss
            best_epoch=epoch
            path=R/'weights/last_visual_block_best.pt'
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.partial')
            torch.save({key:value.detach().cpu().clone() for key,value in last.state_dict().items()},tmp)
            tmp.replace(path)
            write(R/'runs/best_checkpoint.json',dict(epoch=epoch,real_validation_loss=best,
                  mean_feature_drift=drift,checkpoint_sha256=sha(path)))
        write(R/'runs/training_history.json',dict(baseline_validation_loss=baseline_loss,
              best_epoch=best_epoch,best_validation_loss=best,history=history,
              generated_labels_used=False))
        print('PE_LAST_BLOCK_EPOCH',epoch,val_loss,drift,'best',best_epoch,flush=True)
    write(R/'results/training_summary.json',dict(complete=True,baseline_validation_loss=baseline_loss,
          best_validation_loss=best,best_epoch=best_epoch,
          validation_improvement=baseline_loss-best,history=history,
          acceptable_checkpoint=best_epoch>0,
          architecture_unchanged=True,real_only=True,feature_drift_bound=MAX_VALIDATION_DRIFT))
    state('complete',complete=True,best_epoch=best_epoch,
          acceptable_checkpoint=best_epoch>0)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention',complete=False,error=repr(error))
        raise
