#!/usr/bin/env bash
set -euo pipefail
ROOT=/autodl-fs/data/data/IN-WM
cd "$ROOT"
TASK=${1:?Usage: bash week5_dino/preflight.sh dino_or_jepa output_directory}
OUT=${2:?Provide a NEW output directory}
if [[ "$TASK" == dino ]]; then
  PY=/root/envs/dino_wm/bin/python
  for repeat in 1 2; do
    "$PY" -u week5_dino/run.py --worker worker_v2.py --split smoke --limit 1 \
      --model both --max-mpc 3 --output "$OUT/repeat$repeat"
  done
elif [[ "$TASK" == jepa ]]; then
  PY=$ROOT/envs/jepa_wms/bin/python
  for repeat in 1 2; do
    "$PY" -u week5_jepa/run.py --split smoke --limit 1 --output "$OUT/repeat$repeat"
  done
else
  echo 'Task must be dino or jepa' >&2; exit 2
fi
"$PY" week5_dino/check_pair.py "$OUT/repeat1" "$OUT/repeat2"
echo 'PREFLIGHT FINISHED: reset/goal reproduced. Inspect metrics before scaling up.'
