"""The same two-affine-layer real-only predictor with explicit target scaling."""
import copy,time
import numpy as np
import torch
from torch import nn
from mlp_dynamics import inputs

class RobustMLP:
 def __init__(self,config,seed):self.config=config;self.seed=seed
 def fit(self,train,validation,denominator):
  import extract_fresh as resources
  torch.set_num_threads(1);torch.manual_seed(self.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  x=inputs(train);y=np.diff(train,axis=1);vx=inputs(validation);vy=np.diff(validation,axis=1)
  self.mu=x.reshape(-1,x.shape[-1]).mean(0);self.sd=np.maximum(x.reshape(-1,x.shape[-1]).std(0),1e-5)
  self.ymu=y.mean(0)
  self.scale=np.maximum(y.std(0),1e-5) if self.config['mode']=='coordinate' else np.maximum(np.std(y-self.ymu,axis=(0,2)),1e-5)[:,None]
  tx=torch.from_numpy(((x-self.mu)/self.sd).reshape(-1,x.shape[-1]).astype('float32'));ty=torch.from_numpy(((y-self.ymu)/self.scale).reshape(-1,y.shape[-1]).astype('float32'))
  vtx=torch.from_numpy(((vx-self.mu)/self.sd).reshape(-1,x.shape[-1]).astype('float32'));vtarget=torch.from_numpy(vy.astype('float32'))
  self.net=nn.Sequential(nn.Linear(x.shape[-1],self.config['width']),nn.GELU(),nn.Dropout(self.config['dropout']),nn.Linear(self.config['width'],y.shape[-1]))
  device=torch.device('cpu')
  if torch.cuda.is_available():
   try:resources.gpu_guard();device=torch.device('cuda')
   except RuntimeError as e:
    if 'Foreign CUDA workload' not in str(e):raise
  self.training_device=str(device);self.net.to(device);tx=tx.to(device);ty=ty.to(device);vtx=vtx.to(device);vtarget=vtarget.to(device)
  mu=torch.from_numpy(self.ymu.astype('float32')).to(device);scale=torch.from_numpy(self.scale.astype('float32')).to(device);den=torch.tensor(denominator,dtype=torch.float32,device=device)
  opt=torch.optim.AdamW(self.net.parameters(),lr=self.config['lr'],weight_decay=self.config['wd'])
  best=float('inf');weights=None;stale=0;self.history=[];started=time.monotonic()
  generator=torch.Generator().manual_seed(self.seed)
  for epoch in range(180):
   if device.type=='cuda':
    try:resources.gpu_guard()
    except RuntimeError as e:
     if 'Foreign CUDA workload' not in str(e):raise
     self.net.cpu();tx=tx.cpu();ty=ty.cpu();vtx=vtx.cpu();vtarget=vtarget.cpu();mu=mu.cpu();scale=scale.cpu();den=den.cpu()
     for state in opt.state.values():
      for key,value in state.items():
       if torch.is_tensor(value):state[key]=value.cpu()
     torch.cuda.empty_cache();device=torch.device('cpu');self.training_device+=' -> cpu_yielded_to_foreign'
   lr=self.config['lr']*(.05+.95*.5*(1+np.cos(np.pi*epoch/180)))
   for group in opt.param_groups:group['lr']=lr
   self.net.train();order=torch.randperm(len(tx),generator=generator)
   for start in range(0,len(tx),512):
    ix=order[start:start+512].to(device);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.l1_loss(self.net(tx[ix]),ty[ix]) if self.config['loss']=='l1' else torch.nn.functional.smooth_l1_loss(self.net(tx[ix]),ty[ix],beta=self.config['beta'])
    if not torch.isfinite(loss):raise ValueError('Nonfinite real-only training loss')
    loss.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.);opt.step()
   self.net.eval()
   with torch.inference_mode():
    p=self.net(vtx).reshape(len(validation),4,y.shape[-1])*scale+mu;q=(vtarget-p).abs().mean(-1);score=float((q/den).mean());physical=float(q.mean())
   self.history.append(dict(epoch=epoch+1,real_validation_stage_normalized_mae=score,real_validation_mae=physical))
   if score<best:
    best=score;weights={k:v.detach().cpu().clone() for k,v in self.net.state_dict().items()};self.best_epoch=epoch+1;stale=0
   else:stale+=1
   if epoch%10==0:print('NORMALIZED_REAL_MLP',self.seed,self.config['name'],epoch+1,score,flush=True)
   if stale>=25 or time.monotonic()-started>240:break
  if weights is None:raise ValueError('No valid model')
  self.net.cpu().load_state_dict(weights);self.net.eval().requires_grad_(False);self.validation_score=best;self.seconds=time.monotonic()-started
  del tx,ty,vtx,vtarget,mu,scale,den,opt
  if torch.cuda.is_initialized():torch.cuda.empty_cache()
  return self
 def residuals(self,z):
  x=inputs(z).reshape(-1,z.shape[-1]*3+4)
  with torch.inference_mode():p=self.net(torch.from_numpy(((x-self.mu)/self.sd).astype('float32'))).numpy()
  p=p.reshape(len(z),4,z.shape[-1])*self.scale+self.ymu;return np.diff(z,axis=1)-p
 def errors(self,z):return np.mean(self.residuals(z)**2,axis=2)
