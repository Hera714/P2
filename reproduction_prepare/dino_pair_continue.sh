#!/usr/bin/env bash
set -euo pipefail
ROOT=/autodl-fs/data/data/IN-WM
OUT=$ROOT/runs/reproduction/dino_pair_v1
cd "$ROOT/external/dino_wm"
export DATASET_DIR=$ROOT/data WANDB_MODE=disabled OMP_NUM_THREADS=1 PYTHONPATH=$PWD
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu SDL_VIDEODRIVER=dummy
while ps -p 1728 -o stat= | grep -q '^[^Z]'; do sleep 10; done
test -s "$OUT/official/episode_results.json"
test -s "$OUT/official/timing.json"
mkdir -p "$OUT/official_extra" "$OUT/trained_extra"
echo 'Starting three preselected extra episodes: 0,1,3, offset 0'
DINO_CASE_IDS=0,1,3 /root/envs/dino_wm/bin/python -u "$ROOT/reproduction_prepare/dino_pair_capture.py" \
 "ckpt_base_path=$OUT/models" model_name=official model_epoch=latest n_evals=3 seed=99 hydra.job.chdir=true \
 "hydra.run.dir=$OUT/official_extra" > "$OUT/official_extra.console.log" 2>&1
echo 'Starting trained model on the original saved targets'
/root/envs/dino_wm/bin/python -u "$ROOT/reproduction_prepare/dino_pair_capture.py" \
 "ckpt_base_path=$OUT/models" model_name=trained model_epoch=best n_evals=10 seed=99 goal_source=file \
 "+goal_file_path=$OUT/official/plan_targets.pkl" hydra.job.chdir=true \
 "hydra.run.dir=$OUT/trained" > "$OUT/trained.console.log" 2>&1
echo 'Starting trained model on the three additional saved targets'
/root/envs/dino_wm/bin/python -u "$ROOT/reproduction_prepare/dino_pair_capture.py" \
 "ckpt_base_path=$OUT/models" model_name=trained model_epoch=best n_evals=3 seed=99 goal_source=file \
 "+goal_file_path=$OUT/official_extra/plan_targets.pkl" hydra.job.chdir=true \
 "hydra.run.dir=$OUT/trained_extra" > "$OUT/trained_extra.console.log" 2>&1
echo 'Starting action sensitivity probe'
/root/envs/dino_wm/bin/python -u "$ROOT/reproduction_prepare/dino_action_probe.py" > "$OUT/action_response.log" 2>&1
echo 'ALL_PHASES_COMPLETED'
