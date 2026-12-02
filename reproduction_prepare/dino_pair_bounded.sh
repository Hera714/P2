#!/usr/bin/env bash
set -euo pipefail
ROOT=/autodl-fs/data/data/IN-WM
PRE=$ROOT/runs/reproduction/dino_pair_v1
OUT=$ROOT/runs/reproduction/dino_pair_mpc3
cd "$ROOT/external/dino_wm"
export DATASET_DIR=$ROOT/data WANDB_MODE=disabled OMP_NUM_THREADS=1 PYTHONPATH=$PWD
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu SDL_VIDEODRIVER=dummy
for phase in official_main official_extra trained_main trained_extra; do
  model=${phase%%_*}; group=${phase#*_}; epoch=latest; [[ $model == trained ]] && epoch=best
  target="$PRE/official/plan_targets.pkl"; n=10
  if [[ $group == extra ]]; then target="$PRE/official_extra/plan_targets.pkl"; n=3; fi
  mkdir -p "$OUT/$phase"
  echo "START $phase $(date -Is)"
  /root/envs/dino_wm/bin/python -u "$ROOT/reproduction_prepare/dino_pair_capture.py" \
    "ckpt_base_path=$PRE/models" "model_name=$model" "model_epoch=$epoch" "n_evals=$n" seed=99 \
    goal_source=file "+goal_file_path=$target" planner.max_iter=3 hydra.job.chdir=true \
    "hydra.run.dir=$OUT/$phase" > "$OUT/$phase.console.log" 2>&1
  test -s "$OUT/$phase/episode_results.json"
  test -s "$OUT/$phase/timing.json"
  echo "FINISHED $phase $(date -Is)"
done
/root/envs/dino_wm/bin/python -u "$ROOT/reproduction_prepare/dino_action_probe.py" > "$OUT/action_response.log" 2>&1
echo 'ALL_PHASES_COMPLETED'
