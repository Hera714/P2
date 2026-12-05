#!/usr/bin/env bash
set -euo pipefail
cd /autodl-fs/data/data/IN-WM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
PY=/root/envs/lewm/bin/python
$PY week7_support/pack_lewm.py --split formal
$PY -u week7_support/eval_suite.py --backend lewm --stage preflight --output runs/week7/lewm/preflight_all_v1
$PY week7_support/validate_eval.py --backend lewm --input runs/week7/lewm/preflight_all_v1
$PY -u week7_support/eval_suite.py --backend lewm --stage formal --output runs/week7/lewm/formal_v1
