"""Independent AUROC, AP, Acc, bAcc, FPR and recall check for v20 outputs."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score,average_precision_score,balanced_accuracy_score,roc_auc_score

R=Path(__file__).resolve().parent
GEN=['ADM','BigGAN','GLIDE','Midjourney','SDv1.4','SDv1.5','VQDM','Wukong']
KEYS=['auroc','ap','acc','bacc','real_fpr','fake_recall']


def metrics(y,s,t):
    pred=s>t
    return dict(auroc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),
                acc=float(accuracy_score(y,pred)),bacc=float(balanced_accuracy_score(y,pred)),
                real_fpr=float(pred[y==0].mean()),fake_recall=float(pred[y==1].mean()))


def one_population(prefix,summary_file,expected_y,expected_g):
    official=json.loads((R/summary_file).read_text())
    per_seed=[]
    for seed in range(3):
        with np.load(R/f'{prefix}_seed{seed}.npz',allow_pickle=False) as data:
            y,s,g=data['labels'],data['scores'],data['subsets']
        assert np.array_equal(y,expected_y) and np.array_equal(g,expected_g)
        assert len(s)==len(y) and np.isfinite(s).all()
        tau=json.loads((R/f'frozen_selection_seed{seed}.json').read_text())['thresholds']['0.05']
        per={name:metrics(y[g==name],s[g==name],tau) for name in GEN}
        pooled=metrics(y,s,tau)
        macro={key:float(np.mean([per[name][key] for name in GEN])) for key in KEYS}
        assert abs(macro['acc']-macro['bacc'])<1e-12
        assert abs(pooled['acc']-pooled['bacc'])<1e-12
        per_seed.append(macro)
    calculated={key:dict(mean=float(np.mean([row[key] for row in per_seed])),
                         std=float(np.std([row[key] for row in per_seed],ddof=1))) for key in KEYS}
    for key in KEYS:
        for statistic in ['mean','std']:
            assert abs(calculated[key][statistic]-official['summary'][key][statistic])<1e-12, (prefix,key,statistic)
    return calculated


test=json.loads((R/'test_manifest.json').read_text())
test_y=np.array([r['label'] for r in test])
test_g=np.array([r['subset'] for r in test])
with np.load(R.parent/'pe_format_audit_v19/paired_scores.npz',allow_pickle=False) as data:
    paired_y=data['labels']
    paired_g=data['subsets']
result=dict(original_100k=one_population('original','summary.json',test_y,test_g),
            paired_jpeg95_1024=one_population('paired_jpeg95','paired_jpeg95_summary.json',paired_y,paired_g),
            status='passed',seeds=3,acc_equals_bacc_per_balanced_generator=True)
(R/'independent_metrics_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
