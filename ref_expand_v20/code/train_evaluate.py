"""Refit the unchanged two-layer real-only predictor on 24k genuine images."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

B = Path('/root/saysee_pe_v7')
R = B/'ref_expand_v20'
for path in [B/'code', B/'optimization_v8/code', B/'optimization_v10/code',
             B/'optimization_v12/code', B/'optimization_v13/code',
             B/'optimization_v18/code']:
    sys.path.insert(0, str(path))
from acquire import sha
from conditional_calibration import ConditionalCalibration, nuisance
from evaluate_fresh import load as load_fresh, report as report_base
from reverse_direction import reverse_sequence
from robust_mlp import RobustMLP
from run_merge import ResidualRunner
from trajectory_core import group_split, threshold

KEYS = ['auroc', 'ap', 'acc', 'bacc', 'real_fpr', 'fake_recall']
CONFIG = dict(name='huber_1024', loss='huber', beta=.5, width=1024,
              mode='stage', lr=.0001, wd=.001, dropout=.05)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def state(stage, **more):
    write(R/'runs/training_status.json', dict(stage=stage,
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), **more))


def load_new(rows):
    path = R/'features/new_real'
    cfg = json.loads((path/'config.json').read_text())
    if cfg['manifest_sha256'] != sha(R/'runs/new_real_manifest.json'):
        raise ValueError('New real manifest changed')
    fp = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if not json.loads((path/'progress.json').read_text())['complete']:
        raise ValueError('New real PE features incomplete')
    zs = []
    expected = 0
    for shard in sorted(path.glob('*.npz')):
        meta = json.loads(shard.with_suffix('.json').read_text())
        if meta['sha256'] != sha(shard) or meta['fingerprint'] != fp:
            raise ValueError('New real PE shard changed')
        with np.load(shard, allow_pickle=False) as data:
            z, idx = data['z'], data['indices']
        if not np.array_equal(idx, np.arange(expected,expected+len(z))):
            raise ValueError('New real PE row order changed')
        zs.append(z)
        expected += len(z)
    out = np.concatenate(zs)
    if len(out) != len(rows) or out.shape[1:] != (5,1280):
        raise ValueError('Wrong new real PE feature shape')
    return out


def energy(errors, norm):
    return np.mean(np.abs((errors.astype('float64')-norm['center'])
                          /np.sqrt(norm['variance'])), axis=2)


def score(calibrator, q, x):
    u = (calibrator.residual(q,x)-calibrator.center)/calibrator.scale
    return np.median(np.abs(u), axis=1)


def report(y, values, groups, tau):
    result = report_base(y, values, groups, tau)
    decision = values > tau
    result['pooled']['acc'] = float(np.mean(decision == y))
    for name, item in result['per_generator'].items():
        mask = groups == name
        item['acc'] = float(np.mean(decision[mask] == y[mask]))
        if abs(item['acc']-item['bacc']) > 1e-12:
            raise ValueError('Acc and bAcc differ despite balanced test stratum: '+name)
    result['macro']['acc'] = float(np.mean([item['acc'] for item in result['per_generator'].values()]))
    if abs(result['pooled']['acc']-result['pooled']['bacc']) > 1e-12:
        raise ValueError('Pooled Acc and bAcc differ despite balanced test population')
    return result


def main():
    os.nice(19)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not json.loads((R/'runs/feature_status.json').read_text()).get('complete'):
        raise RuntimeError('New genuine PE features incomplete')
    oldrows = json.loads((B/'runs/real_manifest.json').read_text())
    newrows = json.loads((R/'runs/new_real_manifest.json').read_text())
    rows = oldrows+newrows
    if len(rows) != 24000 or len({r['source_id'] for r in rows}) != len(rows):
        raise ValueError('Expected 24k unique training source IDs')
    state('loading_24k_real_features', complete=False)
    oldz = load_fresh('real')
    newz = load_new(newrows)
    if len(oldz) != len(oldrows):
        raise ValueError('Old real PE feature count changed')
    physical = np.concatenate([oldz,newz])
    z = reverse_sequence(physical)
    x = nuisance(physical,rows)
    write(R/'runs/protocol.json', dict(core='frozen PE-Core-G14-448, traditional four-step Gaussian blur-to-clear, unchanged two-layer real-only predictor',
         reference_real_count=len(rows), source_counts={s:sum(r['source']==s for r in rows) for s in sorted({r['source'] for r in rows})},
         training_config=CONFIG, selection='Fixed Huber1024 configuration chosen before 24k data and any new benchmark evaluation',
         fit='Three seeded source-group splits; no generated images in training, normalization or calibration',
         threshold='Real-only independent 5% FPR quantile; 1% and 10% auxiliary',
         metric='Report AUROC, AP, Acc, bAcc, real FPR and fake recall; Acc equals bAcc for each balanced GenImage stratum',
         test='Original GenImage 100k, already exposed in prior optimization; developmental',
         caveat='Original real test JPEG vs generated test PNG; paired codec control reported separately'))
    frozen = {}
    for seed in range(3):
        out = R/'results'/f'seed{seed}'
        out.mkdir(parents=True,exist_ok=True)
        split = group_split(rows,seed)
        if any(len(v)<1000 for v in split.values()):
            raise ValueError('Insufficient real split: '+str(seed))
        train, val = z[split['train']], z[split['validation']]
        den = np.maximum(np.mean(np.abs(np.diff(train,axis=1)),axis=(0,2)),1e-12)
        state('real_only_huber1024_fit', seed=seed, complete=False)
        model = RobustMLP(CONFIG,seed).fit(train,val,den)
        residual = model.residuals(val).astype('float64')
        norm = dict(center=residual.mean(0),
                    variance=np.maximum(residual.var(0,ddof=1),1e-12))
        runner = ResidualRunner(model,train[:32])
        q = np.concatenate([energy(runner.residuals(z[i:i+512]),norm)
                            for i in range(0,len(z),512)])
        control = runner.control
        events = runner.events.copy()
        runner.close()
        calibrator = ConditionalCalibration().fit(q[split['distribution']],x[split['distribution']])
        taus = {str(a):threshold(score(calibrator,q[split['threshold']],x[split['threshold']]),a)
                for a in [.01,.05,.10]}
        frozen[seed] = dict(model=model,norm=norm,calibrator=calibrator,thresholds=taus)
        path = out/'models.joblib'
        joblib.dump(frozen[seed],path,compress=3)
        write(out/'frozen_selection.json', dict(seed=seed,config=CONFIG,split_counts={k:len(v) for k,v in split.items()},
              real_validation_mae=model.validation_score, best_epoch=model.best_epoch,
              training_seconds=model.seconds, training_device=model.training_device,
              thresholds=taus, gpu_cpu_control=control, resource_events=events,
              model_sha256=sha(path), real_only=True, test_labels_used=False))
        print('REAL_MODEL_FROZEN',seed,model.validation_score,taus,flush=True)
    write(R/'runs/all_models_frozen.json', dict(complete=True, model_sha256={str(s):sha(R/f'results/seed{s}/models.joblib') for s in range(3)},
                                               reference_manifest_sha256=sha(R/'runs/combined_real_manifest.json')))
    state('evaluating_original_100k_test', complete=False)
    testrows = json.loads((B/'runs/test_manifest.json').read_text())
    physical_test = load_fresh('test')
    test = reverse_sequence(physical_test)
    xt = nuisance(physical_test,testrows)
    y = np.array([r['label'] for r in testrows])
    groups = np.array([r['subset'] for r in testrows])
    metrics = {}
    for seed in range(3):
        state('evaluating_original_100k_test',seed=seed,complete=False)
        f = frozen[seed]
        runner = ResidualRunner(f['model'],z[:32])
        q = np.concatenate([energy(runner.residuals(test[i:i+512]),f['norm'])
                            for i in range(0,len(test),512)])
        control = runner.control
        events = runner.events.copy()
        runner.close()
        values = score(f['calibrator'],q,xt)
        reports = {a:report(y,values,groups,t) for a,t in f['thresholds'].items()}
        metrics[seed] = reports
        out = R/'results'/f'seed{seed}'
        write(out/'metrics.json',reports)
        write(out/'inference_control.json',dict(gpu_cpu=control,resource_events=events))
        np.savez_compressed(out/'predictions.npz',scores=values,labels=y,subsets=groups)
        print('EXPANDED_REFERENCE_RESULT',seed,reports['0.05']['macro'],flush=True)
    summary = {k:dict(mean=float(np.mean([metrics[s]['0.05']['macro'][k] for s in range(3)])),
                      std=float(np.std([metrics[s]['0.05']['macro'][k] for s in range(3)],ddof=1))) for k in KEYS}
    per = {g:{k:dict(mean=float(np.mean([metrics[s]['0.05']['per_generator'][g][k] for s in range(3)])),
                       std=float(np.std([metrics[s]['0.05']['per_generator'][g][k] for s in range(3)],ddof=1)))
              for k in KEYS} for g in sorted(set(groups))}
    # Reuse the already completed paired JPEG95 control as a fixed robustness check.
    paired_dir = B/'format_audit_v19'
    paired_rows = json.loads((paired_dir/'runs/jpeg_manifest.json').read_text())
    paired_z = []
    for shard in sorted((paired_dir/'features').glob('*.npz')):
        with np.load(shard,allow_pickle=False) as data:
            paired_z.append(data['z'])
    paired_z = np.concatenate(paired_z)
    if len(paired_rows) != 1024 or paired_z.shape != (1024,5,1280):
        raise ValueError('Paired format-control population changed')
    paired_reverse = reverse_sequence(paired_z)
    paired_x = nuisance(paired_z,paired_rows)
    paired_y = np.array([r['label'] for r in paired_rows])
    paired_groups = np.array([r['subset'] for r in paired_rows])
    paired_results = {}
    for seed in range(3):
        f = frozen[seed]
        runner = ResidualRunner(f['model'],z[:32])
        q = np.concatenate([energy(runner.residuals(paired_reverse[i:i+512]),f['norm'])
                            for i in range(0,len(paired_reverse),512)])
        runner.close()
        values = score(f['calibrator'],q,paired_x)
        paired_results[seed] = report(paired_y,values,paired_groups,f['thresholds']['0.05'])
        np.savez_compressed(R/f'results/seed{seed}/paired_jpeg95_predictions.npz',
                            scores=values,labels=paired_y,subsets=paired_groups)
    paired_summary = {k:dict(mean=float(np.mean([paired_results[s]['macro'][k] for s in range(3)])),
                             std=float(np.std([paired_results[s]['macro'][k] for s in range(3)],ddof=1)))
                      for k in KEYS}
    write(R/'results/paired_jpeg95_summary.json',dict(complete=True,summary=paired_summary,
          per_seed=paired_results,source_population=1024,threshold_from_original_real_only_reference=True,
          caveat='Original real still carries JPEG traces; JPEG95 bAcc uses threshold calibrated on original reference images'))
    write(R/'results/summary.json',dict(complete=True,summary=summary,per_generator=per,
          test_images=len(testrows),seed_count=3,reference_real_images=len(rows),
          developmental_test=True,format_confound_unresolved=True))
    write(R/'results/verification.json',dict(status='passed',original_test_manifest_sha256=sha(B/'runs/test_manifest.json'),
          reference_manifest_sha256=sha(R/'runs/combined_real_manifest.json'),
          model_freeze_sha256=sha(R/'runs/all_models_frozen.json'),
          all_test_access_after_model_freeze=True,real_only_training=True,
          threshold_from_independent_real_partition=True))
    state('complete',complete=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention',complete=False,error=repr(error))
        raise
