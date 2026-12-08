"""Run the authorized real-only PE last-block pilot after earlier PE stages."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

B=Path('/root/saysee_pe_v7')
R=B/'pe_finetune_v22'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def state(stage,**more):
    write(R/'runs/orchestrator_status.json',dict(stage=stage,pid=os.getpid(),
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more))


def status(path):
    return json.loads(path.read_text()) if path.exists() else {}


def wait_prerequisite():
    p=B/'sigma_pilot_v21/runs/status.json'
    while True:
        current=status(p)
        if current.get('stage')=='complete' and current.get('complete'):
            return
        if current.get('stage')=='needs_attention':
            raise RuntimeError('v21 Gaussian pilot stopped: '+str(current.get('error')))
        state('waiting_for_v20_and_v21',prior_stage=current.get('stage'))
        time.sleep(30)


def gpu_idle():
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,check=True)
    return not any(row.strip() for row in query.stdout.splitlines())


def run_script(name):
    path=R/'code'/(name+'.py')
    log=R/'logs'/(name+'.log')
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with log.open('ab') as output:
        process=subprocess.Popen([sys.executable,'-u',str(path)],cwd=R,env=env,
                                 stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                                 start_new_session=True)
        state('running_'+name,child_pid=process.pid)
        code=process.wait()
    if code!=0:
        raise RuntimeError(name+' exited '+str(code)+'; see '+str(log))


def main():
    os.nice(19)
    lock=(R/'runs/orchestrator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    wait_prerequisite()
    v20=status(B/'ref_expand_v20/results/summary.json')
    if not v20.get('complete'):
        raise RuntimeError('v20 full-test result missing')
    if all(v20['summary'][key]['mean']>=.95 for key in ['auroc','ap','acc','bacc']):
        state('complete',complete=True,finetune_skipped='All four full-test metrics already reached 95%')
        return
    state('fine_tuning_authorized_after_unmet_goal',complete=False,
          prior_full_test_metrics={key:v20['summary'][key]['mean'] for key in ['auroc','ap','acc','bacc']})
    while not gpu_idle():
        state('waiting_for_exclusive_GPU',next_stage='last_block_real_only_finetune')
        time.sleep(30)
    run_script('train_last_block')
    train=status(R/'runs/train_status.json')
    if train.get('stage')!='complete' or not train.get('complete'):
        raise RuntimeError('Last-block training status incomplete')
    while not gpu_idle():
        state('waiting_for_exclusive_GPU',next_stage='pilot_classification_evaluation')
        time.sleep(30)
    run_script('evaluate_pilot')
    evaluation=status(R/'runs/evaluation_status.json')
    if evaluation.get('stage')!='complete' or not evaluation.get('complete'):
        raise RuntimeError('Pilot evaluation status incomplete')
    state('complete',complete=True,
          full_100k_evaluation_candidate=evaluation.get('full_100k_evaluation_candidate'))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention',complete=False,error=repr(error))
        raise
