#!/usr/bin/env bash
set -euo pipefail
cd /autodl-fs/data/data/IN-WM
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/root/envs/dino_wm/bin/python
test -f runs/week7/dino/preflight_v2/preflight_validation.json
$PY -u week7_support/eval_suite.py --backend dino --stage preflight --models cov30 cov100 --output runs/week7/dino/coverage_preflight_v1
$PY week7_support/validate_eval.py --backend dino --input runs/week7/dino/coverage_preflight_v1 --expected-cases 4
$PY -u week7_support/eval_suite.py --backend dino --stage formal --output runs/week7/dino/formal_v1
$PY -u week7_support/rollout_eval.py --backend dino
$PY -u week7_support/diagnose.py --backend dino
$PY week7_support/report.py
$PY week7_support/verify.py
