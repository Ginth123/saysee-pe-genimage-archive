"""Acquire immutable PE assets and audit the unmodified GenImage mirror."""
import concurrent.futures as cf, hashlib, json, os, shutil, threading, time, zipfile
from pathlib import Path
import requests
R=Path('/root/saysee_pe_v7')
_sessions=threading.local()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def request(url,**kw):
 errors=[]
 for host in ['https://hf-mirror.com','https://huggingface.co']:
  u=url.replace('https://huggingface.co',host)
  try:
   if not hasattr(_sessions,'by_host'):_sessions.by_host={}
   if host not in _sessions.by_host:_sessions.by_host[host]=requests.Session()
   r=_sessions.by_host[host].get(u,timeout=(15,90),**kw);r.raise_for_status();return r
  except Exception as e:errors.append(str(e))
 raise RuntimeError(str(errors))
def download(url,path,size,digest):
 path=Path(path);state=path.with_suffix('.download.json');part=path.with_suffix('.partial')
 if path.exists():
  if path.stat().st_size!=size or sha(path)!=digest:raise ValueError('Existing asset corrupt')
  return
 if shutil.disk_usage(R).free<size+(25<<30):raise RuntimeError('Disk reserve insufficient')
 old=json.loads(state.read_text()) if state.exists() else {};done=set(old.get('done',[]))
 if done and (not part.exists() or part.stat().st_size!=size):raise ValueError('Invalid resume file')
 if not part.exists():
  with part.open('wb') as f:f.truncate(size)
 import threading
 lock=threading.Lock();chunk=32<<20;begin=time.time();previous_elapsed=old.get('elapsed',0)
 def one(i):
  if i in done:return
  start=i*chunk;end=min(size,start+chunk)-1
  for attempt in range(5):
   try:
    with request(url+f'?part={i}&retry={attempt}',headers={'Range':f'bytes={start}-{end}'},stream=True) as r:
     if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('Range mismatch')
     count=0
     with part.open('r+b') as f:
      f.seek(start)
      for b in r.iter_content(1<<20):
       if count+len(b)>end-start+1:raise ValueError('Range oversized')
       f.write(b);count+=len(b)
     if count!=end-start+1:raise ValueError('Range truncated')
    with lock:
     done.add(i);write(state,dict(done=sorted(done),total=size,completed_bytes=sum(min(chunk,size-j*chunk) for j in done),elapsed=previous_elapsed+time.time()-begin))
    return
   except Exception:
    if attempt==4:raise
    time.sleep(min(2**attempt,10))
 with cf.ThreadPoolExecutor(int(os.environ.get('PE_DOWNLOAD_WORKERS','4'))) as pool:list(pool.map(one,range((size+chunk-1)//chunk)))
 if sha(part)!=digest:raise ValueError('Asset SHA256 mismatch')
 part.replace(path);write(path.with_suffix('.verified.json'),dict(bytes=size,sha256=digest,source=url));print('VERIFIED',path,flush=True)
def weight():
 download('https://huggingface.co/facebook/PE-Core-G14-448/resolve/a6046680086f67d1f24d4b465a240de0578dfc0b/PE-Core-G14-448.pt',R/'weights/PE-Core-G14-448.pt',9677371030,'516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f')
def testset():
 meta=request('https://huggingface.co/api/datasets/jzousz/GenImage?blobs=true').json();write(R/'runs/test_source.json',meta)
 f=next(x for x in meta['siblings'] if x['rfilename']=='genimage_test.zip')
 if f['lfs']['sha256']!='1ee98d0958a5905b4e1b2f7f44bb384069704cad8f70e741512e1911e29dba97':raise ValueError('Previously audited mirror changed')
 archive=R/'data/genimage_test.zip'
 download('https://huggingface.co/datasets/jzousz/GenImage/resolve/'+meta['sha']+'/genimage_test.zip',archive,f['size'],f['lfs']['sha256'])
 mapping={'adm_imagenet':'ADM','biggan_imagenet':'BigGAN','glide_imagenet':'GLIDE','midjourney_imagenet':'Midjourney','sdv4_imagenet':'SDv1.4','sdv5_imagenet':'SDv1.5','vqdm_imagenet':'VQDM','wukong_imagenet':'Wukong'}
 rows=[];counts={}
 from PIL import Image
 with zipfile.ZipFile(archive) as z:
  for e in z.infolist():
   if e.is_dir():continue
   parts=Path(e.filename).parts
   if len(parts)!=4 or parts[0]!='test' or parts[1] not in mapping or parts[2] not in ['ai','nature']:raise ValueError('Unexpected zip member')
   dest=R/'data/GenImage'/e.filename;dest.parent.mkdir(parents=True,exist_ok=True)
   data=z.read(e);digest=hashlib.sha256(data).hexdigest()
   if not dest.exists() or sha(dest)!=digest:dest.write_bytes(data)
   with Image.open(dest) as im:w,h=im.size;fmt=im.format;im.verify()
   row=dict(path=str(dest),subset=mapping[parts[1]],label=int(parts[2]=='ai'),source_id=e.filename,sha256=digest,width=w,height=h,format=fmt,source='GenImage',group_id=parts[-1],pixel_storage='original_image')
   rows.append(row);k=row['subset']+'/'+parts[2];counts[k]=counts.get(k,0)+1
 for s in mapping.values():
  for cls in ['ai','nature']:
   if counts.get(s+'/'+cls)!=(8000 if s=='SDv1.5' else 6000):raise ValueError('Wrong benchmark population')
 write(R/'runs/test_manifest.json',rows)
 write(R/'runs/test_integrity.json',dict(complete=True,images=len(rows),counts=counts,crc_and_sha_all_images=True,official_mirror_byte_equivalence=False))
 print('TESTSET_READY',len(rows),flush=True)
if __name__=='__main__':
 R.mkdir(exist_ok=True)
 for p in ['runs','weights','data','logs']:(R/p).mkdir(exist_ok=True)
 write(R/'runs/acquisition.json',dict(stage='downloading',complete=False,pid=os.getpid()))
 try:
  with cf.ThreadPoolExecutor(2) as pool:
   for f in [pool.submit(weight),pool.submit(testset)]:f.result()
  write(R/'runs/acquisition.json',dict(stage='complete',complete=True))
 except Exception as e:write(R/'runs/acquisition.json',dict(stage='failed',complete=False,error=repr(e)));raise
