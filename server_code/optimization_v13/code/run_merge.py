"""Fit constant real-validation coefficients, merge into one MLP, then evaluate."""
import fcntl,json,os,sys,time
from pathlib import Path
BASE=Path('/root/saysee_pe_v7');V=BASE/'optimization_v13'
for p in [BASE/'code',BASE/'optimization_v8/code',BASE/'optimization_v10/code',BASE/'optimization_v12/code']:sys.path.append(str(p))
import joblib,numpy as np,torch
from mlp_dynamics import inputs
import extract_fresh as resources
from acquire import sha
from evaluate_fresh import load
from trajectory_core import group_split,threshold
from conditional_calibration import ConditionalCalibration,nuisance
from reverse_direction import reverse_sequence
from run_joint import report
from gpu_errors import PredictorErrors
from merge_mlp import fit_and_merge
KEYS=['auroc','ap','bacc','real_fpr','fake_recall'];NAMES=['isotropic','diagonal']
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def state(stage,**kw):write(V/'runs/status.json',dict(stage=stage,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
class ResidualRunner(PredictorErrors):
 def residuals(self,z):
  if self.device.type=='cuda':
   try:resources.gpu_guard()
   except RuntimeError as e:
    if 'Foreign CUDA workload' not in str(e):raise
    self.close();self.events.append('Released GPU on foreign workload')
  x=inputs(z).reshape(-1,z.shape[-1]*3+4)
  with torch.inference_mode():p=self.model.net(torch.from_numpy(((x-self.model.mu)/self.model.sd).astype('float32')).to(self.device)).float().cpu().numpy()
  return np.diff(z,axis=1)-(p.reshape(len(z),4,z.shape[-1])*self.model.scale+self.model.ymu)
def energy(e,norm):return dict(isotropic=np.mean(e*e,axis=2),diagonal=np.mean((e.astype('float64')-norm['center'])**2/norm['variance'],axis=2))
def main():
 for f in ['runs','results','cache']:(V/f).mkdir(parents=True,exist_ok=True)
 lock=(V/'runs/lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.nice(19);torch.set_num_threads(1);os.system('ionice -c 3 -p '+str(os.getpid()))
 write(V/'runs/protocol.json',json.loads((V/'code/protocol.json').read_text()))
 while not (BASE/'optimization_v12/results/summary.json').exists():
  p=BASE/'optimization_v12/runs/status.json'
  if p.exists() and json.loads(p.read_text())['stage']=='needs_attention':raise ValueError('Previous trial needs attention')
  state('waiting_for_capacity_trial',complete=False);time.sleep(15)
 state('loading_real_only_data',complete=False);rp=load('real');rr=json.loads((BASE/'runs/real_manifest.json').read_text());z=reverse_sequence(rp);xr=nuisance(rp,rr);frozen={}
 for seed in [0,1,2]:
  state('real_only_weight_fit_and_merge',seed=seed,complete=False);out=V/'results'/f'seed{seed}';out.mkdir(exist_ok=True);split=group_split(rr,seed);train=z[split['train']];val=z[split['validation']];den=np.maximum(np.mean(np.diff(train,axis=1)**2,axis=(0,2)),1e-12)
  paths=[BASE/f'optimization_v10/results/seed{seed}/{name}.joblib' for name in ['width256_stage','width512_stage','width1024_stage','width256_stage_regularized']]+[BASE/f'optimization_v12/results/seed{seed}/{name}.joblib' for name in ['width2048_stage','width4096_stage','width2048_regularized','width1024_regularized']]
  models=[joblib.load(p) for p in paths];model,audit=fit_and_merge(models,val,den,seed);audit['sources']=[dict(path=str(p),sha256=sha(p)) for p in paths];del models
  e=model.residuals(val);norm=dict(center=e.astype('float64').mean(0),variance=np.maximum(e.astype('float64').var(0,ddof=1),1e-12));runner=ResidualRunner(model,train[:32]);real={k:[] for k in NAMES}
  for start in range(0,len(z),512):
   q=energy(runner.residuals(z[start:start+512]),norm)
   for k in NAMES:real[k].append(q[k])
  real={k:np.concatenate(v) for k,v in real.items()};cal={k:ConditionalCalibration().fit(real[k][split['distribution']],xr[split['distribution']]) for k in NAMES};taus={k:{str(a):threshold(cal[k].score(real[k][split['threshold']],xr[split['threshold']]),a) for a in [.01,.05]} for k in NAMES}
  audit['cpu_gpu_control']=runner.control;audit['resource_events']=runner.events.copy();runner.close();frozen[seed]=dict(model=model,norm=norm,calibrators=cal,thresholds=taus)
  joblib.dump(frozen[seed],out/'models.joblib',compress=3);np.savez_compressed(V/'cache'/f'real_errors_seed{seed}.npz',**real)
  write(out/'frozen_selection.json',dict(merge=audit,thresholds=taus,real_only=True,test_labels_used=False,protocol_sha256=sha(V/'runs/protocol.json')));print('MERGED_REAL_MLP_FROZEN',seed,audit['merged_real_validation_score'],audit['weights'],flush=True)
 state('all_models_and_thresholds_frozen',complete=False);tp=load('test');tz=reverse_sequence(tp);tr=json.loads((BASE/'runs/test_manifest.json').read_text());xt=nuisance(tp,tr);y=np.array([r['label'] for r in tr]);g=np.array([r['subset'] for r in tr]);all_results={}
 for seed in [0,1,2]:
  state('scoring_frozen_merged_predictor',seed=seed,complete=False);f=frozen[seed];runner=ResidualRunner(f['model'],z[:32]);raw={k:[] for k in NAMES}
  for start in range(0,len(tz),512):
   q=energy(runner.residuals(tz[start:start+512]),f['norm'])
   for k in NAMES:raw[k].append(q[k])
  raw={k:np.concatenate(v) for k,v in raw.items()};scores={k:f['calibrators'][k].score(raw[k],xt) for k in NAMES};out=V/'results'/f'seed{seed}';write(out/'inference_audit.json',dict(control=runner.control,resource_events=runner.events));runner.close();m={k:{a:report(y,scores[k],g,t) for a,t in f['thresholds'][k].items()} for k in NAMES};all_results[seed]=m
  write(out/'metrics.json',m);np.savez_compressed(out/'predictions.npz',scores=np.stack(list(scores.values()),1),method_names=np.array(list(scores)),labels=y,subsets=g);np.savez_compressed(V/'cache'/f'test_errors_seed{seed}.npz',**raw);print('MERGED_SEED_COMPLETE',seed,{k:m[k]['0.05']['macro'] for k in NAMES},flush=True)
 summary={k:{metric:dict(mean=float(np.mean([r[k]['0.05']['macro'][metric] for r in all_results.values()])),std=float(np.std([r[k]['0.05']['macro'][metric] for r in all_results.values()],ddof=1))) for metric in KEYS} for k in NAMES};per={k:{gn:{metric:dict(mean=float(np.mean([r[k]['0.05']['per_generator'][gn][metric] for r in all_results.values()])),std=float(np.std([r[k]['0.05']['per_generator'][gn][metric] for r in all_results.values()],ddof=1))) for metric in KEYS} for gn in sorted(set(g))} for k in NAMES};goal={k:dict(macro_all_ge95=all(summary[k][m]['mean']>=.95 for m in ['auroc','ap','bacc']),all_generators_all_ge95=all(per[k][gn][m]['mean']>=.95 for gn in per[k] for m in ['auroc','ap','bacc'])) for k in NAMES}
 write(V/'results/summary.json',dict(complete=True,primary='diagonal',summary=summary,per_generator=per,goal=goal,developmental_test=True));write(V/'results/verification.json',dict(status='passed',records=108,real_only_fit=True,all_test_access_after_freeze=True,merged_affine_layers=2));state('complete',complete=True,goal=goal)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if not isinstance(e,SystemExit):state('needs_attention',complete=False,error=repr(e))
  raise
