#!/usr/bin/env bash
set -euo pipefail
ROOT=${PROJECT_ROOT:-/autodl-fs/data/data/IN-WM}
RUN=${DINO_RUN_DIR:-$ROOT/runs/reproduction/dino}
BASE=$ROOT/runs/reproduction/dino_eval_models
OUT=$ROOT/runs/reproduction/dino_eval
export DATASET_DIR=$ROOT/data WANDB_MODE=disabled OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
test -f "$RUN/checkpoints/model_best.pth"
test -f "$RUN/hydra.yaml"
mkdir -p "$BASE/outputs" "$OUT"
if [[ ! -e "$BASE/outputs/official" ]]; then ln -s "$ROOT/checkpoints/outputs/pusht" "$BASE/outputs/official"; fi
if [[ ! -e "$BASE/outputs/trained" ]]; then ln -s "$RUN" "$BASE/outputs/trained"; fi
cd "$ROOT/external/dino_wm"
for entry in official:latest trained:best; do
  model=${entry%:*}; epoch=${entry#*:}; mkdir -p "$OUT/$model"
  /root/envs/dino_wm/bin/python -u plan.py --config-name=plan_pusht_local.yaml \
    "ckpt_base_path=$BASE" "model_name=$model" "model_epoch=$epoch" n_evals=20 seed=99 \
    "hydra.run.dir=$OUT/$model" 2>&1 | tee "$OUT/$model.console.log"
done
