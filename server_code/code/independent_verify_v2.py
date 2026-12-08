"""Independent rank/count metric implementation, including tied anomaly scores."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
V=Path('/root/saysee_genimage/idea_trajectory/revision_v2');I=V.parent

def independent(y,s,tau):
    y=np.asarray(y,dtype=int);p=s>tau;pos=int(y.sum());neg=len(y)-pos
    if min(pos,neg)<=0:raise ValueError('Both classes required')
    auc=(rankdata(s,method='average')[y==1].sum()-pos*(pos+1)/2)/(pos*neg)
    order=np.argsort(-s,kind='stable');ss=s[order];yy=y[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
    tp=np.cumsum(yy)[ends];count=ends+1;ap=np.sum(np.diff(np.r_[0,tp])*(tp/count))/pos
    recall=float(p[y==1].mean());fpr=float(p[y==0].mean())
    return dict(n=len(y),real=neg,fake=pos,auroc=float(auc),ap=float(ap),bacc=(1-fpr+recall)/2,real_fpr=fpr,fake_recall=recall,threshold=tau)

def compare(a,b):
    if set(a)!=set(b):raise ValueError('Metric keys differ')
    for k in a:
        if not np.isclose(a[k],b[k],rtol=0,atol=1e-12):raise ValueError(f'Independent metric differs:{k}:{a[k]}:{b[k]}')

def main():
    tr=json.loads((I/'runs/genimage_manifest.json').read_text());labels=[]
    for r in tr:
        parts=Path(r['path']).parts
        if ('ai' in parts)==('nature' in parts):raise ValueError('Unverifiable directory label')
        labels.append(int('ai' in parts))
    if labels!=[int(r['label']) for r in tr]:raise ValueError('Authenticity label reversal or corruption')
    checked=0
    for slug in ['resize_unit','resize_raw','central_unit','central_raw']:
        out=V/'results'/slug
        for seed in [0,1,2]:
            saved=json.loads((out/f'metrics_seed{seed}.json').read_text());frozen=json.loads((out/f'frozen_calibration_seed{seed}.json').read_text())
            with np.load(out/f'predictions_seed{seed}.npz',allow_pickle=False) as d:
                y=d['labels'];sub=d['subsets'];scores=d['scores'];names=d['method_names'].tolist()
            if y.tolist()!=labels or not np.isfinite(scores).all():raise ValueError('Prediction labels/scores differ')
            for j,name in enumerate(names):
                s=scores[:,j];tau=frozen['thresholds'][name]
                compare(independent(y,s,tau['0.05']),saved[name]['pooled'])
                compare(independent(y,s,tau['0.01']),saved[name]['at_real_calibration_fpr1']);checked+=2
                for group in sorted(set(sub)):
                    mask=sub==group
                    compare(independent(y[mask],s[mask],tau['0.05']),saved[name]['per_subset'][group])
                    compare(independent(y[mask],s[mask],tau['0.01']),saved[name]['per_subset_at_real_calibration_fpr1'][group]);checked+=2
    report=dict(status='passed',test_images=len(tr),authenticity_label_semantics='Directory ai=1, nature=0 verified on every test row',
        metric_records_checked=checked,auroc='Independent Mann-Whitney average-tie-rank formula',ap='Independent descending unique-score threshold grouping',
        bacc_fpr_recall='Independent direct confusion counts at strict score>threshold',absolute_tolerance=1e-12)
    (V/'results/independent_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
