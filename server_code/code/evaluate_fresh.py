"""Fresh real-only fits and frozen calibration; independent PE benchmark metrics."""
import collections, hashlib, json, os, time
import joblib,numpy as np,torch
from acquire import R,write,sha
from trajectory_core import RidgeDynamics,ErrorCDF,threshold,group_split,simple_errors,metrics
from mlp_dynamics import MLPDynamics
from reverse_direction import reverse_sequence
from conditional_calibration import nuisance,ConditionalCalibration
from independent_verify_v2 import independent,compare
KEYS=['auroc','ap','bacc','real_fpr','fake_recall']
def load(name):
 path=R/'features'/name;cfg=json.loads((path/'config.json').read_text());fingerprint=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 if not json.loads((path/'progress.json').read_text())['complete']:raise ValueError('Incomplete features')
 zs=[];expected=0
 for p in sorted(path.glob('*.npz')):
  m=json.loads(p.with_suffix('.json').read_text())
  if m['sha256']!=sha(p) or m['fingerprint']!=fingerprint:raise ValueError('Feature integrity changed')
  with np.load(p,allow_pickle=False) as f:
   if not np.array_equal(f['indices'],np.arange(expected,expected+len(f['z']))):raise ValueError('Feature row mismatch')
   zs.append(f['z']);expected+=len(f['z'])
 return np.concatenate(zs)
def report(y,s,sub,tau):
 per={g:metrics(y[sub==g],s[sub==g],tau) for g in sorted(set(sub))}
 val=dict(pooled=metrics(y,s,tau),per_generator=per,macro={k:float(np.mean([v[k] for v in per.values()])) for k in KEYS})
 compare(independent(y,s,tau),val['pooled'])
 for g,v in per.items():compare(independent(y[sub==g],s[sub==g],tau),v)
 return val
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 testrows=json.loads((R/'runs/test_manifest.json').read_text());rr=json.loads((R/'runs/real_manifest.json').read_text())
 if len(testrows)!=100000 or len(rr)!=8000:raise ValueError('Wrong frozen population')
 if {r['sha256'] for r in rr}&{r['sha256'] for r in testrows}:raise ValueError('Train-test byte leakage')
 if {r['group_id'] for r in rr}&{r['group_id'].lower() for r in testrows}:raise ValueError('Train-test identity leakage')
 for r in testrows:
  if int('/ai/' in r['source_id'])!=r['label']:raise ValueError('Wrong label semantics')
 ref=load('real');physical=load('test');z=reverse_sequence(ref);test=reverse_sequence(physical);xr=nuisance(ref,rr);xt=nuisance(physical,testrows)
 y=np.array([r['label'] for r in testrows]);sub=np.array([r['subset'] for r in testrows]);out=R/'results';all_results={}
 for seed in [0,1,2]:
  dest=out/f'seed{seed}';dest.mkdir(parents=True,exist_ok=True);split=group_split(rr,seed)
  write(dest/'split.json',{k:[rr[i]['source_id'] for i in idx] for k,idx in split.items()});tr=z[split['train']];va=z[split['validation']]
  if seed==0:
   small=tr[:32];zero=float(np.mean(np.diff(small,axis=1)**2));fitted=float(RidgeDynamics(1e-6).fit(small).errors(small).mean())
   write(R/'runs/real_batch_fit_check.json',dict(images=len(small),zero_change_mse=zero,fitted_mse=fitted,relative_error=fitted/max(zero,1e-30),scope='temporary wiring check on training rows; model discarded'))
   if not np.isfinite(fitted) or fitted>=zero*.1:raise ValueError('Cannot fit a real training batch; stop before benchmark')
  candidates=[];best=None;initial_best=None
  for initial in [False,True]:
   for alpha in [.1,1.,10.,100.,1000.,10000.,100000.]:
    model=RidgeDynamics(alpha,initial).fit(tr);loss=float(model.errors(va).mean());candidates.append(dict(initial_only=initial,alpha=alpha,real_validation_mse=loss))
    if not initial and (best is None or loss<best[0]):best=(loss,model)
    if initial and (initial_best is None or loss<initial_best[0]):initial_best=(loss,model)
  mlp=MLPDynamics(seed).fit(tr,va);models=dict(reverse_ridge=best[1],reverse_mlp=mlp,most_blurred_only_ridge=initial_best[1])
  static_mu=tr[:,-1].mean(0);static_var=np.maximum(tr[:,-1].var(0),1e-5)
  def errors(v):
   q={k:m.errors(v) for k,m in models.items()};base=simple_errors(v)
   q.update(reverse_first_step_magnitude=base['single_smoothing'],reverse_trajectory_magnitude=base['trajectory_magnitude'],reverse_previous_change=base['previous_change'],endpoint_magnitude=base['endpoint'])
   q['original_first_smoothing_magnitude']=np.mean((v[:,-1]-v[:,-2])**2,axis=1)[:,None]
   q['original_static_oneclass']=np.mean((v[:,-1]-static_mu)**2/static_var,axis=1)[:,None]
   return q
  distribution=errors(z[split['distribution']]);cdfs={k:ErrorCDF().fit(v) for k,v in distribution.items()}
  cond={k:ConditionalCalibration().fit(distribution[k],xr[split['distribution']]) for k in models}
  def score(v,x):
   q=errors(v);s={k:cdfs[k].score(a).mean(1) for k,a in q.items()};s.update({k+'_conditioned':m.score(q[k],x) for k,m in cond.items()})
   s['reverse_ridge_upper_only']=cdfs['reverse_ridge'].score(q['reverse_ridge'],False).mean(1)
   return s,q
  cal,_=score(z[split['threshold']],xr[split['threshold']]);taus={k:{str(a):threshold(v,a) for a in [.01,.05]} for k,v in cal.items()}
  write(dest/'frozen_calibration.json',dict(seed=seed,counts={k:len(v) for k,v in split.items()},candidates=candidates,thresholds=taus,test_labels_used=False,mlp_trials=mlp.training_trials,protocol_sha256=sha(R/'code/protocol.json'),validation_mse={k:float(m.errors(va).mean()) for k,m in models.items()},zero_change_mse=float(np.mean(np.diff(va,axis=1)**2))))
  joblib.dump(dict(models=models,conditional=cond,cdfs=cdfs,thresholds=taus,static_mean=static_mu,static_variance=static_var),dest/'models.joblib',compress=3)
  scores={k:[] for k in taus};diagnostics={k:[] for k in models}
  for start in range(0,len(test),1024):
   s,q=score(test[start:start+1024],xt[start:start+1024])
   for k,v in s.items():scores[k].append(v)
   for k in diagnostics:diagnostics[k].append(q[k])
  scores={k:np.concatenate(v) for k,v in scores.items()}
  result={k:{str(a):report(y,s,sub,taus[k][str(a)]) for a in [.01,.05]} for k,s in scores.items()}
  write(dest/'metrics.json',result);all_results[str(seed)]=result
  write(dest/'error_diagnostics.json',{k:{str(label):dict(mean=float(np.concatenate(v)[y==label].mean()),stage_mean=np.concatenate(v)[y==label].mean(0).tolist()) for label in [0,1]} for k,v in diagnostics.items()})
  np.savez_compressed(dest/'predictions.npz',scores=np.stack(list(scores.values()),1),method_names=np.array(list(scores)),labels=y,subsets=sub,source_ids=np.array([r['source_id'] for r in testrows]))
  print('FRESH_PE_SEED_COMPLETE',seed,flush=True)
 with np.load(R/'features/text.npz',allow_pickle=False) as f:w=f['w']
 say=physical[:,0].astype('float64')@w;write(out/'say_only_metrics.json',dict(label='Original paper Say-only control; not full SaySee',threshold=.0272,results=report(y,say,sub,.0272)))
 np.savez_compressed(out/'say_only_predictions.npz',scores=say,labels=y,subsets=sub)
 summary={k:{metric:dict(mean=float(np.mean([v[k]['0.05']['macro'][metric] for v in all_results.values()])),std=float(np.std([v[k]['0.05']['macro'][metric] for v in all_results.values()],ddof=1))) for metric in KEYS} for k in scores}
 write(out/'summary.json',dict(complete=True,summary=summary,reference='8000 disjoint training-split real images',prior_test_observed=True,full_SaySee_complete=False))
 write(out/'verification.json',dict(status='passed',test_images=len(y),seeds=3,groups=8,reference_train_test_disjoint=True,independent_AUC_AP_confusion_recomputed=True,all_methods_reported=True))
if __name__=='__main__':main()
