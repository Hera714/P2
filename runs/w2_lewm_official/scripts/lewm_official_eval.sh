#!/bin/bash
# LeWM official Push-T eval (README default: 50 episodes)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/envs/lewm
export STABLEWM_HOME=/autodl-fs/data/data/IN-WM/lewm_storage
export MUJOCO_GL=egl
export WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1

cd /autodl-fs/data/data/IN-WM/external/le-wm
RUN=/autodl-fs/data/data/IN-WM/lewm_storage/runs/w2_lewm_official
LOG=/root/inwm-migration/lewm_official_eval.log
echo "=== OFFICIAL_EVAL_START $(date) ===" > "$LOG"
SECONDS=0
python eval.py --config-name=pusht.yaml policy=pusht/lewm >> "$LOG" 2>&1
RC=$?
echo "=== OFFICIAL_EVAL_RC=$RC WALL=${SECONDS}s $(date) ===" >> "$LOG"

# archive all outputs (videos + results) into run dir
mkdir -p "$RUN/official"
cp /autodl-fs/data/data/IN-WM/lewm_storage/pusht/pusht_results.txt "$RUN/official/" 2>/dev/null
cp /autodl-fs/data/data/IN-WM/lewm_storage/pusht/env_*.mp4 "$RUN/official/" 2>/dev/null
cp "$LOG" "$RUN/official/"
echo "=== ARCHIVED to $RUN/official ===" >> "$LOG"
