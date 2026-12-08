"""Fresh resumable PE five-state embeddings, with strict-FP32 pixel controls."""
import argparse, concurrent.futures as cf, gc, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from acquire import R,write,sha
sys.path.insert(0,str(R/'vendor/perception_models'))
from core.vision_encoder.pe import CLIP
from core.vision_encoder.transforms import get_text_tokenizer
from preprocess import five_crops
from trajectory_core import gaussian_step
from saysee import prompt_groups,say_direction
OWN_DRIVER_PID=None

def gpu_guard():
 global OWN_DRIVER_PID
 p=R/'runs/real_acquisition.json'
 if p.exists() and json.loads(p.read_text()).get('stage')=='failed':raise RuntimeError('Reference acquisition failed; preserve feature shards and stop')
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
 active=[int(x.strip()) for x in s.splitlines() if x.strip().isdigit()]
 # NVML may expose host PIDs while Python runs in a container PID namespace.
 # With a live allocated CUDA context, exactly one compute context must be ours.
 # If there is more than one, never infer ownership from memory size or names.
 if OWN_DRIVER_PID is None and torch.cuda.is_initialized() and torch.cuda.memory_allocated()>0 and len(active)==1:
  OWN_DRIVER_PID=active[0]
  write(R/'runs/guard_pid_mapping.json',dict(container_pid=os.getpid(),driver_pid=OWN_DRIVER_PID,method='unique live CUDA context after exclusive admission'))
 foreign=[pid for pid in active if pid not in [os.getpid(),OWN_DRIVER_PID]]
 if foreign:raise RuntimeError('Foreign CUDA workload: '+str(foreign))
def load():
 gpu_guard();p=R/'weights/PE-Core-G14-448.pt'
 if sha(p)!='516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f':raise ValueError('PE checkpoint SHA differs')
 m=CLIP.from_config('PE-Core-G14-448',pretrained=False)
 original=m.load_state_dict
 def strict(s,strict=False,**kw):return original(s,strict=True,**kw)
 m.load_state_dict=strict;m.load_ckpt(str(p));del m.load_state_dict
 m.eval().requires_grad_(False);return m
def text_features(m):
 p=R/'features/text.npz'
 if p.exists():return
 gpu_guard();m.cuda();texts=sorted({s for g in prompt_groups() for k in ['generated','names','real'] for s in g[k]});tokenizer=get_text_tokenizer(m.context_length);z=[]
 with torch.inference_mode():
  for pos in range(0,len(texts),16):
   gpu_guard();z.append(m.encode_text(tokenizer(texts[pos:pos+16]).cuda(),normalize=True).float().cpu().numpy())
 embeddings=np.concatenate(z);np.savez(p,texts=np.array(texts),embeddings=embeddings,w=say_direction(texts,embeddings));m.cpu();gc.collect();torch.cuda.empty_cache()
def crops(r):
 if sha(r['path'])!=r['sha256']:raise ValueError('Image source SHA differs')
 with Image.open(r['path']) as im:return [np.asarray(c).copy() for c in five_crops(im)]
def encode(m,pixels,amp=True,batch=32):
 values=[]
 with torch.inference_mode():
  for pos in range(0,len(pixels),batch):
   gpu_guard();x=torch.from_numpy(pixels[pos:pos+batch]).permute(0,3,1,2).float().cuda()/255.;zs=[]
   for stage in range(5):
    if stage:x=gaussian_step(x)
    with torch.autocast('cuda',dtype=torch.float16,enabled=amp):z=m.encode_image((x-.5)/.5,normalize=False)
    zs.append(F.normalize(z.float(),dim=-1).cpu().numpy())
   values.append(np.stack(zs,1))
 return np.concatenate(values)
def sequence(m,rr,amp=True,batch=32):
 with cf.ThreadPoolExecutor(4) as pool:groups=list(pool.map(crops,rr))
 unique=[];lookup={};inv=[]
 for group in groups:
  for crop in group:
   key=crop.tobytes()
   if key not in lookup:lookup[key]=len(unique);unique.append(crop)
   inv.append(lookup[key])
 z=encode(m,np.stack(unique),amp,batch)[np.array(inv)]
 return z.reshape(len(rr),5,5,-1).mean(1)
def control(m,rr):
 p=R/'runs/numerical_control.json'
 if p.exists():return
 # Fixed identity-only selection across generator and source; all outputs retained.
 groups={}
 for r in rr:groups.setdefault(r.get('subset',r['source'])+'/'+str(r['label']),r)
 sample=list(groups.values())[:18];records=[]
 for r in sample:
  a=sequence(m,[r],True,8);f=sequence(m,[r],False,4)
  if not np.isfinite(f).all() or not np.isfinite(a).all():raise ValueError('Pixel precision control nonfinite')
  da=np.diff(a,axis=1);df=np.diff(f,axis=1)
  records.append(dict(source_id=r['source_id'],feature_max_abs=float(np.max(np.abs(a-f))),step_relative_error=(np.linalg.norm(da-df,axis=-1)/np.maximum(np.linalg.norm(df,axis=-1),1e-12)).tolist()))
 write(p,dict(status='completed_not_lossless',sample_count=len(sample),records=records,precision='FP32 no TF32 vs FP16 autocast encoder; Gaussian and normalization FP32'))
def extract(m,name):
 import pe_speed
 batch=pe_speed.configure()
 rr=json.loads((R/f'runs/{name}_manifest.json').read_text());out=R/'features'/name;out.mkdir(parents=True,exist_ok=True)
 config=dict(model='PE-Core-G14-448',checkpoint_sha256='516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f',manifest_sha256=sha(R/f'runs/{name}_manifest.json'),extract_sha256=sha(__file__),gaussian_sha256=sha(R/'code/trajectory_core.py'),preprocess_sha256=sha(R/'code/preprocess.py'),precision='FP16_encoder_FP32_Gaussian_and_normalization_no_TF32',physical_order=[0,1,2,3,4],crop_pooling='mean_5_unit_crops_no_postnorm',batch=batch,speed_proof_sha256=sha(R/'runs/speed_benchmark.json') if (R/'runs/speed_benchmark.json').exists() else None)
 if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:raise ValueError('Feature configuration changed')
 write(out/'config.json',config);fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();start_time=time.time();done=0
 for start in range(0,len(rr),64):
  p=out/f'{start:07d}.npz';meta=p.with_suffix('.json');n=min(64,len(rr)-start)
  if p.exists() and meta.exists():
   d=json.loads(meta.read_text())
   if d['fingerprint']!=fingerprint or d['sha256']!=sha(p):raise ValueError('Cached feature corruption')
  else:
   began=time.time()
   try:z=sequence(m,rr[start:start+n],batch=batch)
   except torch.cuda.OutOfMemoryError:
    gc.collect();torch.cuda.empty_cache();z=sequence(m,rr[start:start+n],batch=8)
   if not np.isfinite(z).all() or z.shape[:2]!=(n,5):raise ValueError('Invalid trajectory')
   with p.with_suffix('.partial').open('wb') as f:np.savez(f,z=z,indices=np.arange(start,start+n))
   p.with_suffix('.partial').replace(p);write(meta,dict(count=n,sha256=sha(p),fingerprint=fingerprint,seconds=time.time()-began))
  done+=n;write(out/'progress.json',dict(complete=done==len(rr),completed=done,total=len(rr),elapsed=time.time()-start_time))
  if start%512==0:print('PE_FEATURES',name,done,len(rr),flush=True)
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 while not (R/'weights/PE-Core-G14-448.verified.json').exists() or not (R/'runs/test_manifest.json').exists():time.sleep(20)
 while (R/'runs/speed_benchmark.active').exists():time.sleep(10)
 m=load();text_features(m);m.visual.cuda();test=json.loads((R/'runs/test_manifest.json').read_text());control(m,test)
 extract(m,'test')
 while not (R/'runs/real_manifest.json').exists():
  p=R/'runs/real_acquisition.json'
  if p.exists() and json.loads(p.read_text()).get('stage')=='failed':raise RuntimeError('Real training acquisition failed; see real_acquisition.log')
  time.sleep(20)
 from audit_overlap import main as overlap_audit
 overlap_audit()
 extract(m,'real');write(R/'runs/feature_status.json',dict(complete=True))
if __name__=='__main__':main()
