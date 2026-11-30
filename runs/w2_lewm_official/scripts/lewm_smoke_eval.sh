#!/bin/bash
# LeWM official Push-T smoke eval (2 episodes)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/envs/lewm
export STABLEWM_HOME=/autodl-fs/data/data/IN-WM/lewm_storage
export MUJOCO_GL=egl
export WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1

cd /autodl-fs/data/data/IN-WM/external/le-wm
LOG=/root/inwm-migration/lewm_smoke_eval.log
echo "=== SMOKE_EVAL_START $(date) ===" > "$LOG"
SECONDS=0
python eval.py --config-name=pusht.yaml policy=pusht/lewm eval.num_eval=2 \
  >> "$LOG" 2>&1
RC=$?
echo "=== SMOKE_EVAL_RC=$RC WALL=${SECONDS}s $(date) ===" >> "$LOG"
