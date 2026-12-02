#!/usr/bin/env bash
set -euo pipefail
ROOT=/autodl-fs/data/data/IN-WM
RUN=$ROOT/runs/reproduction/lewm/w4_pair_v1
export STABLEWM_HOME=$ROOT/lewm_storage PYTHONPATH=$ROOT/external/le-wm
export MUJOCO_GL=egl WANDB_MODE=disabled OMP_NUM_THREADS=1
mkdir -p "$RUN"
cd "$ROOT/external/le-wm"
echo 'EXPORT TRAINED BEST'
/root/envs/lewm/bin/python -u "$ROOT/reproduction_prepare/lewm_export.py" \
  --checkpoint /root/.cache/stable-pretraining/runs/20261201/163705/2007ba488972/checkpoints/best.ckpt \
  --config "$STABLEWM_HOME/checkpoints/week4_lewm/config.yaml" --name w4_pair_v1/trained
mkdir -p "$STABLEWM_HOME/checkpoints/w4_pair_v1/official"
cp -n "$STABLEWM_HOME/checkpoints/pusht/lewm/weights.pt" "$STABLEWM_HOME/checkpoints/w4_pair_v1/official/weights.pt"
cp -n "$STABLEWM_HOME/checkpoints/pusht/lewm/config.json" "$STABLEWM_HOME/checkpoints/w4_pair_v1/official/config.json"
sha256sum "$STABLEWM_HOME/checkpoints/w4_pair_v1/"{official,trained}/weights.pt > "$RUN/checkpoint_sha256.txt"
for label in official trained; do
  echo "START $label $(date -Is)"
  /root/envs/lewm/bin/python -u eval.py --config-name=pusht.yaml \
    "policy=w4_pair_v1/$label" eval.num_eval=20 seed=42 \
    "output.filename=${label}_results.txt" 2>&1 | tee "$RUN/$label.console.log"
  echo "COMPLETE $label $(date -Is)"
done
echo 'PAIR_EVALUATION_COMPLETE'
