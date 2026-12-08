"""Bounded FP32 predictor inference with an exclusive GPU admission check."""
import numpy as np
import torch
from mlp_dynamics import inputs
import extract_fresh as resources

class PredictorErrors:
 def __init__(self,model,real_control):
  self.model=model;self.device=torch.device('cpu');self.events=[]
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  cpu=model.errors(real_control)
  if torch.cuda.is_available():
   try:
    resources.gpu_guard();self.device=torch.device('cuda');self.model.net.to(self.device)
   except RuntimeError as e:
    if 'Foreign CUDA workload' not in str(e):raise
    self.events.append('foreign GPU context: CPU inference')
  gpu=self.errors(real_control)
  self.control=dict(max_absolute_error=float(np.max(np.abs(cpu-gpu))),max_relative_error=float(np.max(np.abs(cpu-gpu)/np.maximum(cpu,1e-12))),device=str(self.device))
  if self.control['max_relative_error']>1e-4:
   self.close();self.events.append('GPU/CPU numerical control failed: retained CPU inference')
 def errors(self,z):
  if self.device.type=='cuda':
   try:resources.gpu_guard()
   except RuntimeError as e:
    if 'Foreign CUDA workload' not in str(e):raise
    self.close();self.events.append('foreign GPU context appeared: released own GPU tensors')
  x=inputs(z).reshape(-1,z.shape[-1]*3+4)
  with torch.inference_mode():
   p=self.model.net(torch.from_numpy(((x-self.model.mu)/self.model.sd).astype('float32')).to(self.device)).float().cpu().numpy()
  p=p.reshape(len(z),4,z.shape[-1])*self.model.scale+self.model.ymu
  return np.mean((np.diff(z,axis=1)-p)**2,axis=2)
 def close(self):
  self.model.net.cpu();self.device=torch.device('cpu')
  if torch.cuda.is_initialized():torch.cuda.empty_cache()
