"""Advance authorized PE stages in order after genuine-reference acquisition."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

B=Path('/root/saysee_pe_v7')
R=B/'ref_expand_v20'
P=B/'sigma_pilot_v21'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def state(stage,**more):
    write(R/'runs/supervisor_status.json',dict(stage=stage,pid=os.getpid(),
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more))


def status(path):
    return json.loads(path.read_text()) if path.exists() else {}


def wait_existing(path,stage):
    while True:
        s=status(path)
        if s.get('stage')=='complete' and s.get('complete'):
            return
        if s.get('stage')=='needs_attention':
            raise RuntimeError(stage+' stopped: '+str(s.get('error')))
        pid=s.get('pid')
        if pid and not (Path('/proc')/str(pid)).exists():
            raise RuntimeError(stage+' process disappeared before completion')
        state('waiting_for_'+stage,progress=s)
        time.sleep(30)


def gpu_idle():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          text=True,capture_output=True,check=True)
    return not any(x.strip() for x in result.stdout.splitlines())


def run_stage(name,root,script,status_file,needs_gpu):
    existing=status(status_file)
    if existing.get('stage')=='complete' and existing.get('complete'):
        state(name+'_already_complete')
        return
    if needs_gpu:
        while not gpu_idle():
            state('waiting_for_exclusive_GPU',next_stage=name)
            time.sleep(30)
    root.joinpath('logs').mkdir(parents=True,exist_ok=True)
    log=root/'logs'/('supervisor_'+name+'.log')
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with log.open('ab') as out:
        child=subprocess.Popen([sys.executable,'-u',str(script)],cwd=root,env=env,
                               stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                               start_new_session=True)
        state('running_'+name,child_pid=child.pid)
        code=child.wait()
    s=status(status_file)
    if code!=0 or s.get('stage')!='complete' or not s.get('complete'):
        raise RuntimeError(name+' failed; child exit '+str(code)+' status '+str(s))
    state(name+'_complete')


def main():
    os.nice(19)
    lock=(R/'runs/supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    wait_existing(R/'runs/acquisition_status.json','real_acquisition')
    run_stage('real_PE_extraction',R,R/'code/extract_new.py',R/'runs/feature_status.json',True)
    run_stage('real_only_training_and_evaluation',R,R/'code/train_evaluate.py',R/'runs/training_status.json',False)
    run_stage('sigma_pilot',P,P/'code/run.py',P/'runs/status.json',True)
    state('complete',complete=True)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention',complete=False,error=repr(error))
        raise
