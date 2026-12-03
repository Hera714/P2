#!/usr/bin/env bash
set -euo pipefail
ROOT=/autodl-fs/data/data/IN-WM
PY=/root/envs/lewm/bin/python
OUT=${1:?Usage: bash week5_lewm/serial_eval.sh NEW_OUTPUT_DIRECTORY}
cd "$ROOT"
if [[ -e "$OUT" ]]; then echo 'Output already exists; use a new directory' >&2; exit 2; fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/serial.console.log") 2>&1
echo 'PRECHECK: first smoke case, both checkpoints; stop on any error'
"$PY" -u week5_lewm/run.py --split smoke --limit 1 --model both --output "$OUT/preflight"
for split in smoke validation formal; do
  echo "STAGE START $split $(date -Is)"
  "$PY" -u week5_lewm/run.py --split "$split" --model both --output "$OUT/$split"
  "$PY" -u week5_lewm/summarize.py "$OUT/$split"
  echo "STAGE COMPLETE $split $(date -Is)"
done
echo 'ALL_STAGES_COMPLETE'
