"""Dependency continuation for already-started planning, not a monitoring service."""
import fcntl,subprocess,time
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');out=ROOT/'runs/week7/lewm';out.mkdir(parents=True,exist_ok=True)
lock=(out/'postprocess.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while not (out/'formal_v1/COMPLETE').exists():time.sleep(30)
subprocess.run(['/root/envs/lewm/bin/python','-u',str(ROOT/'week7_support/rollout_eval.py'),'--backend','lewm'],cwd=ROOT,check=True)
subprocess.run(['/root/envs/lewm/bin/python',str(ROOT/'week7_support/report.py')],cwd=ROOT,check=True)
(out/'POSTPROCESS_COMPLETE').write_text('Reference rollout, probe and report updated\n')
