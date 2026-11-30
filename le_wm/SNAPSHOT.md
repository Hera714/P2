# LeWM code snapshot

- Upstream: https://github.com/lucas-maes/le-wm
- Commit: `8edfeb3` (`fix data config`)
- Snapshot date: 2026-11-30
- Original server path: `/autodl-fs/data/data/IN-WM/external/le-wm`
- `$STABLEWM_HOME` used for all runs: `/autodl-fs/data/data/IN-WM/lewm_storage`

## What is included

```
train.py  eval.py  jepa.py  module.py  utils.py
config/train/   lewm.yaml, data/{pusht,dmc,ogb,tworoom}.yaml,
                model/lewm.yaml, launcher/local.yaml
config/eval/    pusht.yaml, solver/{cem,adam}.yaml, launcher/local.yaml,
                cube.yaml, reacher.yaml, tworoom.yaml
README.md  LICENSE  assets/lewm.gif
```

## What is excluded and why

- `.git/` — upstream history is not retained (clean snapshot, same policy as `dino_wm/`).
- `outputs/` — per-run Hydra directories. Their `config.yaml` / `overrides.yaml` /
  `eval.log` are archived as text in `runs/w2_lewm_official/config/` and `smoke/`,
  `official/`.
- `__pycache__/`, `*.pyc` — Python caches.

## Local adaptations

No source file in this tree was edited for the Week-2 reproduction. The two
adaptations live outside the code snapshot and are archived under
`runs/w2_lewm_official/scripts/`:

1. `lewm_setup_checkpoint.py` — remaps the HF checkpoint's transformers 4.x ViT
   key names to the installed transformers 5.20.2 naming, and writes the result
   to `$STABLEWM_HOME/checkpoints/pusht/lewm/` where `eval.py`'s
   `load_pretrained("pusht/lewm")` expects it.
2. `lewm_*_eval.sh` — set `STABLEWM_HOME`, `MUJOCO_GL`, `WANDB_MODE` and archive
   the outputs; they are wrappers, not code changes.

`stable-worldmodel` was pinned/downgraded to `0.1.0` because the repo's
`HDF5Dataset` API was removed in 0.1.1. Exact package versions are in
`runs/w2_lewm_official/config/environment.txt`.
