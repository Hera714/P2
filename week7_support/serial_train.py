"""Detached single-GPU coverage jobs; never train both concurrently."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM')
out=ROOT/'runs/week7/coverage_v1';out.mkdir(parents=True,exist_ok=True)
lock=(out/'serial.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert (ROOT/'runs/week7/smoke_train_cov30/COMPLETE').exists(),'Smoke must pass first'
record=dict(pid=os.getpid(),phase='starting',budget_per_job=10000,order=['30','100'],started_at_unix=time.time())
def status():
    p=out/'status.json';tmp=out/'status.tmp';tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(p)
status()
try:
    for coverage in ['30','100']:
        record.update(phase='training',active_coverage=coverage);status()
        print('START formal coverage',coverage,'updates=10000',flush=True)
        child=subprocess.Popen(['bash',str(ROOT/'week7_support/train_coverage.sh'),coverage,'formal'],cwd=ROOT)
        record['child_pid']=child.pid;status();rc=child.wait()
        if rc:raise RuntimeError(f'coverage{coverage} returned {rc}')
        assert (out/f'cov{coverage}/COMPLETE').exists()
        record.setdefault('completed',[]).append(coverage);status()
    record.update(phase='training_complete',finished_at_unix=time.time());status()
    next_stage=ROOT/'week7_support/next_stage.sh'
    if next_stage.exists():
        record['phase']='evaluation_pipeline';status()
        subprocess.run(['bash',str(next_stage)],cwd=ROOT,check=True)
        record['phase']='pipeline_complete';status()
except Exception as error:
    record.update(phase='failed',error=repr(error));status();raise
