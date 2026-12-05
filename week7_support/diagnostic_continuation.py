"""Attach diagnostics to the previously launched LeWM postprocessing job."""
import fcntl,subprocess,time
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');base=ROOT/'runs/week7/lewm'
lock=(base/'diagnostic_continuation.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while not (base/'POSTPROCESS_COMPLETE').exists():time.sleep(30)
subprocess.run(['/root/envs/lewm/bin/python','-u',str(ROOT/'week7_support/diagnose.py'),'--backend','lewm'],cwd=ROOT,check=True)
subprocess.run(['/root/envs/lewm/bin/python',str(ROOT/'week7_support/report.py')],cwd=ROOT,check=True)
(base/'DIAGNOSTICS_COMPLETE').write_text('Selected actual-action and native-cost diagnostics complete\n')
