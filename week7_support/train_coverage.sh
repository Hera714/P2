#!/usr/bin/env bash
set -euo pipefail
ROOT=/autodl-fs/data/data/IN-WM
COVERAGE=${1:?coverage30 or100}
MODE=${2:-formal}
[[ "$COVERAGE" == 30 || "$COVERAGE" == 100 ]]
export DINO_ACCUM=4 DINO_VAL_BATCHES=20
if [[ "$MODE" == smoke ]]; then
  export DINO_MAX_STEPS=5 DINO_VAL_EVERY=5
  OUT=$ROOT/runs/week7/smoke_train_cov$COVERAGE
else
  export DINO_MAX_STEPS=10000 DINO_VAL_EVERY=500
  OUT=$ROOT/runs/week7/coverage_v1/cov$COVERAGE
fi
export DATASET_DIR=$ROOT/data WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu
export PYTHONPATH=$ROOT:$ROOT/external/dino_wm
mkdir -p "$OUT"
if [[ -f "$OUT/COMPLETE" ]]; then
  echo "Already complete: $OUT";exit 0
fi
nvidia-smi > "$OUT/nvidia-smi.txt"
git -C "$ROOT/external/dino_wm" rev-parse HEAD > "$OUT/code_commit.txt"
cd "$ROOT/external/dino_wm"
/root/envs/dino_wm/bin/python -u "$ROOT/week7_support/train.py" \
  env=pusht has_decoder=false model.train_decoder=false model.train_encoder=false \
  training.batch_size=8 training.seed=0 hydra.job.chdir=true "hydra.run.dir=$OUT" \
  env.dataset._target_=week7_support.dataset.load \
  "+env.dataset.coverage=$COVERAGE" \
  2>&1 | tee -a "$OUT/console.log"
