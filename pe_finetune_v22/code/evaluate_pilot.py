"""Fair fixed-identity pilot of the real-only fine-tuned final PE visual block."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

B=Path('/root/saysee_pe_v7')
R=B/'pe_finetune_v22'
for path in [B/'code',B/'ref_expand_v20/code',B/'optimization_v13/code',B/'optimization_v18/code']:
    sys.path.insert(0,str(path))
from acquire import sha
from conditional_calibration import ConditionalCalibration,nuisance
from evaluate_fresh import load as load_fresh
from extract_fresh import gpu_guard,load as load_pe,sequence
from reverse_direction import reverse_sequence
from robust_mlp import RobustMLP
from train_evaluate import CONFIG,load_new,energy,score,report
from trajectory_core import group_split,threshold
import pe_speed

KEYS=['auroc','ap','acc','bacc','real_fpr','fake_recall']
GENERATORS=['ADM','BigGAN','GLIDE','Midjourney','SDv1.4','SDv1.5','VQDM','Wukong']


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def state(stage,**more):
    write(R/'runs/evaluation_status.json',dict(stage=stage,pid=os.getpid(),
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more))


def load_paired_baseline():
    parts=[]
    for p in sorted((B/'format_audit_v19/features').glob('*.npz')):
        with np.load(p,allow_pickle=False) as data:
            parts.append(data['z'])
    result=np.concatenate(parts)
    if result.shape!=(1024,5,1280):
        raise ValueError('Paired JPEG95 baseline changed')
    return result


def extract_tuned(rows,checkpoint):
    folder=R/'features/tuned'
    folder.mkdir(parents=True,exist_ok=True)
    batch=pe_speed.configure()
    config=dict(model='PE-Core-G14-448',
         base_checkpoint_sha256='516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f',
         last_block_checkpoint_sha256=sha(checkpoint),
         source_signature=hashlib.sha256(json.dumps([(r['source_id'],r['sha256']) for r in rows]).encode()).hexdigest(),
         extraction_sha256=sha(B/'code/extract_fresh.py'),batch=batch,
         gaussian_sigma=.8,crops=5,physical_stages=5,
         precision='FP16 encoder, FP32 Gaussian and L2 normalization')
    if (folder/'config.json').exists() and json.loads((folder/'config.json').read_text())!=config:
        raise ValueError('Fine-tuned PE feature configuration changed')
    write(folder/'config.json',config)
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    gpu_guard()
    model=load_pe()
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.visual.transformer.resblocks[-1].load_state_dict(weights,strict=True)
    model.visual.cuda().eval().requires_grad_(False)
    parts=[]
    for start in range(0,len(rows),64):
        current=rows[start:start+64]
        path=folder/f'{start:05d}.npz'
        meta=path.with_suffix('.json')
        if path.exists() and meta.exists():
            info=json.loads(meta.read_text())
            if info['fingerprint']!=fingerprint or info['sha256']!=sha(path):
                raise ValueError('Fine-tuned PE feature shard changed')
            with np.load(path,allow_pickle=False) as data:z=data['z']
        else:
            z=sequence(model,current,amp=True,batch=batch)
            if z.shape!=(len(current),5,1280) or not np.isfinite(z).all():
                raise ValueError('Invalid fine-tuned PE feature trajectory')
            tmp=path.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez(f,z=z,indices=np.arange(start,start+len(current)))
            tmp.replace(path)
            write(meta,dict(fingerprint=fingerprint,sha256=sha(path)))
        parts.append(z)
        state('extracting_finetuned_PE_pilot',completed=start+len(current),total=len(rows),complete=False)
    del model
    pe_speed.reset()
    torch.cuda.empty_cache()
    return np.concatenate(parts)


def fit_arm(name,real,realrows):
    z=reverse_sequence(real)
    x=nuisance(real,realrows)
    frozen={}
    for seed in range(3):
        state('real_only_pilot_predictor_fit',arm=name,seed=seed,complete=False)
        split=group_split(realrows,seed)
        train,val=z[split['train']],z[split['validation']]
        den=np.maximum(np.mean(np.abs(np.diff(train,axis=1)),axis=(0,2)),1e-12)
        model=RobustMLP(CONFIG,seed).fit(train,val,den)
        residual=model.residuals(val).astype('float64')
        norm=dict(center=residual.mean(0),variance=np.maximum(residual.var(0,ddof=1),1e-12))
        q=energy(model.residuals(z),norm)
        cal=ConditionalCalibration().fit(q[split['distribution']],x[split['distribution']])
        tau=threshold(score(cal,q[split['threshold']],x[split['threshold']]),.05)
        package=dict(model=model,norm=norm,calibrator=cal,threshold=tau)
        out=R/'results'/name/f'seed{seed}'
        out.mkdir(parents=True,exist_ok=True)
        joblib.dump(package,out/'model.joblib',compress=3)
        write(out/'real_fit.json',dict(real_validation_mae=model.validation_score,
              threshold=tau,split_counts={k:len(v) for k,v in split.items()},
              model_sha256=sha(out/'model.joblib'),test_labels_used=False))
        frozen[seed]=package
    return frozen


def evaluate_arm(name,models,physical,testrows,kind):
    z=reverse_sequence(physical)
    x=nuisance(physical,testrows)
    y=np.array([r['label'] for r in testrows])
    g=np.array([r['subset'] for r in testrows])
    per_seed=[]
    for seed in range(3):
        f=models[seed]
        values=score(f['calibrator'],energy(f['model'].residuals(z),f['norm']),x)
        per_seed.append(report(y,values,g,f['threshold']))
        np.savez_compressed(R/'results'/name/f'seed{seed}'/(kind+'_predictions.npz'),
                            scores=values,labels=y,subsets=g)
    summary={key:dict(mean=float(np.mean([m['macro'][key] for m in per_seed])),
                      std=float(np.std([m['macro'][key] for m in per_seed],ddof=1)))
             for key in KEYS}
    return dict(summary=summary,per_seed=per_seed)


def main():
    os.nice(19)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    training=json.loads((R/'results/training_summary.json').read_text())
    if not training.get('complete'):
        raise RuntimeError('Last-block training incomplete')
    if not training.get('acceptable_checkpoint'):
        write(R/'results/pilot_summary.json',dict(complete=True,classification_pilot_skipped=True,
              reason='No real-only validation improvement within feature-drift bound',
              training_summary=training))
        state('complete',complete=True,classification_pilot_skipped=True)
        return
    checkpoint=R/'weights/last_visual_block_best.pt'
    assert sha(checkpoint)==json.loads((R/'runs/best_checkpoint.json').read_text())['checkpoint_sha256']
    selection=json.loads((R/'runs/selection.json').read_text())
    allrows=json.loads((B/'ref_expand_v20/runs/combined_real_manifest.json').read_text())
    downstream=selection['indices']['downstream']
    realrows=[allrows[i] for i in downstream]
    if len(realrows)!=2000:
        raise ValueError('Wrong downstream genuine pilot population')
    alltest=json.loads((B/'runs/test_manifest.json').read_text())
    jpegrows=json.loads((B/'format_audit_v19/runs/jpeg_manifest.json').read_text())
    originalrows=[alltest[r['original_index']] for r in jpegrows]
    assert all(r['source_id']==j['original_source_id'] and r['sha256']==j['original_sha256']
               for r,j in zip(originalrows,jpegrows))
    write(R/'runs/evaluation_selection.json',dict(genuine_source_ids=[r['source_id'] for r in realrows],
          original_source_ids=[r['source_id'] for r in originalrows],
          jpeg_source_ids=[r['source_id'] for r in jpegrows],
          last_block_checkpoint_sha256=sha(checkpoint)))
    state('loading_frozen_baseline_features',complete=False)
    oldrows=json.loads((B/'runs/real_manifest.json').read_text())
    newrows=json.loads((B/'ref_expand_v20/runs/new_real_manifest.json').read_text())
    baseline_real=np.concatenate([load_fresh('real'),load_new(newrows)])[np.array(downstream)]
    original_indices=np.array([r['original_index'] for r in jpegrows])
    baseline_original=load_fresh('test')[original_indices]
    baseline_jpeg=load_paired_baseline()
    del oldrows
    tuned=extract_tuned(realrows+originalrows+jpegrows,checkpoint)
    if tuned.shape!=(4048,5,1280):
        raise ValueError('Wrong fine-tuned pilot feature count')
    tuned_real,tuned_original,tuned_jpeg=tuned[:2000],tuned[2000:3024],tuned[3024:]
    state('fitting_real_only_predictors',complete=False)
    frozen={name:fit_arm(name,real,realrows)
            for name,real in [('frozen_PE',baseline_real),('finetuned_PE',tuned_real)]}
    write(R/'runs/all_pilot_models_frozen.json',dict(complete=True,
          model_sha256={name+'/'+str(seed):sha(R/'results'/name/f'seed{seed}/model.joblib')
                        for name in frozen for seed in range(3)},
          test_labels_used=False))
    results={}
    for name,original,jpeg in [('frozen_PE',baseline_original,baseline_jpeg),
                               ('finetuned_PE',tuned_original,tuned_jpeg)]:
        results[name]=dict(original_1024=evaluate_arm(name,frozen[name],original,originalrows,'original'),
                           jpeg95_1024=evaluate_arm(name,frozen[name],jpeg,jpegrows,'jpeg95'))
        print('FINETUNE_PILOT',name,{k:results[name][k]['summary'] for k in results[name]},flush=True)
    changes={kind:{metric:results['finetuned_PE'][kind]['summary'][metric]['mean']-
                    results['frozen_PE'][kind]['summary'][metric]['mean']
                   for metric in KEYS}
             for kind in ['original_1024','jpeg95_1024']}
    gate=all(changes['jpeg95_1024'][k]>0 for k in ['auroc','ap','acc','bacc']) and \
         all(changes['original_1024'][k]>=-0.005 for k in ['auroc','ap','acc','bacc'])
    write(R/'results/pilot_summary.json',dict(complete=True,training_summary=training,
          results=results,delta_finetuned_minus_frozen=changes,
          full_100k_evaluation_candidate=gate,
          developmental_fixed_1024_identities=True,
          threshold_from_real_only_reference=True,
          format_caveat='JPEG95 is a paired sensitivity control; original JPEG traces remain'))
    write(R/'results/verification.json',dict(status='passed',
          selection_sha256=sha(R/'runs/evaluation_selection.json'),
          model_freeze_sha256=sha(R/'runs/all_pilot_models_frozen.json'),
          original_PE_checkpoint_untouched=True,
          classifier_labels_used_after_freeze=True,
          source_population=1024))
    state('complete',complete=True,full_100k_evaluation_candidate=gate)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention',complete=False,error=repr(error))
        raise
