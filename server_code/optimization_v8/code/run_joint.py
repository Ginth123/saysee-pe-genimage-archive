"""Prespecified PE trial; old predictors and representation remain immutable."""
import fcntl,json,os,sys,time
from pathlib import Path
BASE=Path('/root/saysee_pe_v7');V=BASE/'optimization_v8';sys.path.append(str(BASE/'code'))
import joblib,numpy as np,torch
from acquire import sha
from evaluate_fresh import load
from trajectory_core import group_split,simple_errors,threshold,metrics
from conditional_calibration import ConditionalCalibration,nuisance
from reverse_direction import reverse_sequence
from independent_verify_v2 import independent,compare
from joint_calibration import JointCalibration
METHODS=['ridge','mlp','zero_change','previous_change'];KEYS=['auroc','ap','bacc','real_fpr','fake_recall']
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def state(stage,**kw):write(V/'runs/status.json',dict(stage=stage,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
def report(y,s,g,tau):
 per={n:metrics(y[g==n],s[g==n],tau) for n in sorted(set(g))};v=dict(pooled=metrics(y,s,tau),per_generator=per,macro={k:float(np.mean([a[k] for a in per.values()])) for k in KEYS})
 compare(independent(y,s,tau),v['pooled'])
 for n,m in per.items():compare(independent(y[g==n],s[g==n],tau),m)
 return v
def main():
 for f in ['runs','results','cache']:(V/f).mkdir(parents=True,exist_ok=True)
 lock=(V/'runs/lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.nice(19);torch.set_num_threads(2);state('loading_verified_feature_bank',complete=False)
 write(V/'runs/protocol.json',json.loads((V/'code/protocol.json').read_text()))
 rp=load('real');tp=load('test');z=reverse_sequence(rp);tz=reverse_sequence(tp)
 rr=json.loads((BASE/'runs/real_manifest.json').read_text());tr=json.loads((BASE/'runs/test_manifest.json').read_text());xr=nuisance(rp,rr);xt=nuisance(tp,tr)
 if {r['sha256'] for r in rr}&{r['sha256'] for r in tr}:raise ValueError('Reference/test overlap')
 all_results={};checked=0
 for seed in [0,1,2]:
  dest=V/'results'/f'seed{seed}';dest.mkdir(exist_ok=True);state('real_only_joint_calibration',seed=seed,complete=False)
  old=BASE/f'results/seed{seed}';models=joblib.load(old/'models.joblib');split=group_split(rr,seed)
  stamp=dict(model_sha256=sha(old/'models.joblib'),configs={n:sha(BASE/f'features/{n}/config.json') for n in ['real','test']},protocol_sha256=sha(V/'runs/protocol.json'))
  def fields(a):return dict(ridge=models['models']['reverse_ridge'].errors(a),mlp=models['models']['reverse_mlp'].errors(a),zero_change=np.mean(np.diff(a,axis=1)**2,2),previous_change=simple_errors(a)['previous_change'])
  dist=fields(z[split['distribution']]);cal=fields(z[split['threshold']]);joint={};taus={};fitinfo={}
  for name in METHODS:
   cond=models['conditional']['reverse_'+name] if name in ['ridge','mlp'] else ConditionalCalibration().fit(dist[name],xr[split['distribution']])
   joint[name]=JointCalibration().fit(dist[name],xr[split['distribution']],cond)
   for sn,s in joint[name].scores(cal[name],xr[split['threshold']]).items():taus[name+'_'+sn]={str(a):threshold(s,a) for a in [.01,.05]}
   fitinfo[name]=dict(covariance=joint[name].covariance.covariance_.tolist(),shrinkage=float(joint[name].covariance.shrinkage_),correlation=np.corrcoef(joint[name].standardize(dist[name],xr[split['distribution']]).T).tolist())
  write(dest/'frozen_calibration.json',dict(stamp=stamp,thresholds=taus,fit=fitinfo,counts={k:len(v) for k,v in split.items()},test_labels_used=False));joblib.dump(joint,dest/'calibrators.joblib',compress=3)
  collected={k:[] for k in taus};cache={k:[] for k in METHODS};state('scoring_frozen_configs',seed=seed,complete=False)
  for start in range(0,len(tz),1024):
   q=fields(tz[start:start+1024]);x=xt[start:start+1024]
   for name in METHODS:
    cache[name].append(q[name])
    for sn,s in joint[name].scores(q[name],x).items():collected[name+'_'+sn].append(s)
  scores={k:np.concatenate(v) for k,v in collected.items()};np.savez_compressed(V/'cache'/f'errors_seed{seed}.npz',**{k:np.concatenate(v) for k,v in cache.items()})
  y=np.array([r['label'] for r in tr]);g=np.array([r['subset'] for r in tr]);result={}
  for k,s in scores.items():result[k]={a:report(y,s,g,t) for a,t in taus[k].items()};checked+=18
  write(dest/'metrics.json',result);all_results[str(seed)]=result
  np.savez_compressed(dest/'predictions.npz',scores=np.stack(list(scores.values()),1),method_names=np.array(list(scores)),labels=y,subsets=g,source_ids=np.array([r['source_id'] for r in tr]))
  with np.load(old/'predictions.npz',allow_pickle=False) as p:control={n:float(np.max(np.abs(scores[n+'_absolute_mean']-p['scores'][:,p['method_names'].tolist().index('reverse_'+n+'_conditioned')]))) for n in ['ridge','mlp']}
  write(dest/'baseline_regression_control.json',control)
  if max(control.values())>1e-4:raise ValueError('Unchanged score control differs')
  print('JOINT_SEED_COMPLETE',seed,{k:result[k]['0.05']['macro'] for k in ['ridge_joint','mlp_joint']},flush=True)
 summary={k:{m:dict(mean=float(np.mean([r[k]['0.05']['macro'][m] for r in all_results.values()])),std=float(np.std([r[k]['0.05']['macro'][m] for r in all_results.values()],ddof=1))) for m in KEYS} for k in scores}
 per={k:{gn:{m:dict(mean=float(np.mean([r[k]['0.05']['per_generator'][gn][m] for r in all_results.values()])),std=float(np.std([r[k]['0.05']['per_generator'][gn][m] for r in all_results.values()],ddof=1))) for m in KEYS} for gn in sorted(set(g))} for k in scores}
 goal={k:dict(macro_all_ge95=all(summary[k][m]['mean']>=.95 for m in ['auroc','ap','bacc']),all_generators_all_ge95=all(per[k][gn][m]['mean']>=.95 for gn in per[k] for m in ['auroc','ap','bacc'])) for k in ['ridge_joint','mlp_joint']}
 write(V/'results/summary.json',dict(complete=True,primary='mlp_joint',summary=summary,per_generator=per,goal=goal,unchanged_predictors=True,developmental_test=True));write(V/'results/verification.json',dict(status='passed',records=checked,test_images=len(y),real_only_fit=True,unchanged_baseline_scores_verified=True,seeds=3));state('complete',complete=True,goal=goal)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if not isinstance(e,SystemExit):state('needs_attention',error=repr(e),complete=False)
  raise
