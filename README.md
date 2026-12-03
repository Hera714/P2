# P2 — DINO-WM / LeWM Reproduction on AutoDL

Reproduction of **DINO-WM** (frozen DINOv2 world model + CEM planning) and
**LeWM** (end-to-end trainable JEPA world model + latent MPC) on an AutoDL
single-GPU server (RTX 4080 SUPER).

## Layout

- `dino_wm/` — DINO-WM source snapshot (upstream `gaoyuezhou/dino_wm`, commit `0a9492fa`).
  Local-only adaptations: `conf/plan_pusht_local.yaml` (local Hydra launcher),
  `models/dino.py` (loads DINOv2 from a local cache to avoid network checks).
- `le_wm/` — LeWM official source snapshot (upstream `lucas-maes/le-wm`, commit
  `8edfeb3`). See `le_wm/SNAPSHOT.md` for contents and exclusions.
- `runs/` — task-by-task metrics, resolved Hydra configs, logs and **one**
  representative episode video, uploaded selectively:
  - `runs/w1_dino_official/`, `runs/w1_results_summary.md` — Week 1 baseline.
  - `runs/w2_lewm_official/` — Week 2 LeWM: smoke (2 ep), official (50 ep),
    `config/`, `scripts/`, and `grad_probe/` (single training-batch gradient check).
    Start at `runs/w2_lewm_official/README.md`.
- `notes/` — `data_contract.md` (field/task comparison between the two repos),
  `w2_lewm_grad_check.md` (P1 gradient check report).

## Large assets (NOT in this repository)

Datasets (`pusht_expert_train.h5` 46.3 GB and its 13.1 GB `.zst` archive),
checkpoints (about 207 MB across three copies), conda environments (8.4 GB) and
49 of the 50 official episode videos are kept on the AutoDL server only.

Exact byte sizes, server paths, official download URLs and regeneration steps
are documented in **`runs/w2_lewm_official/README.md` §4**. The single
`official/env_0.mp4` is committed as a representative episode (`.gitignore`
has an explicit exception for it).

## Notes

The DINO-WM and LeWM code trees are snapshots; upstream git history is not retained.
Original sources: https://github.com/gaoyuezhou/dino_wm and
https://github.com/lucas-maes/le-wm.

## Week 3 — JEPA-WMs and data contracts

- `jepa_wms/` — upstream JEPA-WMs source snapshot; see `jepa_wms/SNAPSHOT.md` for commit, exclusions and license.
- `runs/w3_jepa/` — selected one-episode planning result, 200-step training and resume evidence, configs, and reproduction scripts. The state decoder was disabled with user approval for this planning run.
- `docs/data_contract.md` — strict fairness feasibility and limits of cross-model comparisons; `benchmarks/throughput.md` — JEPA-WMs single-GPU training throughput and gate caveats.
- `configs/experiment_registry.yaml` — recorded experiments and paths; `data/manifests/` — original dataset provenance and episode manifests. Large checkpoints, raw data, videos and intermediate logs are not included.

Historical paths in these files point to the original AutoDL server layout, not necessarily to paths within this checkout.

## DINO-WM W4/W5 update (2026-12-02)

- [Training fidelity and protocol](reports/reproduction_fidelity.md)
- [Core evaluation metrics](reports/dino_w5_metrics.csv)
- [Paired case analysis](docs/dino_failure_analysis.md)
- [Week 5 planning and boundaries](docs/w5_dino_protocol_plan.md)
- [Evaluation scripts](week5_dino/README.md)

10,000-update self-trained predictor; frozen DINOv2, image+proprio, no decoder. Results use custom MPC<=3, with upstream simulator-assisted early stopping. Official/self-trained success: smoke 15/20 vs 14/20; validation 45/50 vs 42/50; formal 87/100 vs 76/100. These are correlated windows, not independent episode counts. Large weights, datasets and intermediate media remain outside GitHub.

## Week 4 Gate G4

Both self-trained models completed environment planning with successful cases. [Gate checklist](docs/w4_gate_g4.md) and [LeWM fidelity](reports/lewm_w4_fidelity.md) document evidence and limits. LeWM official/self-trained: 19/20 vs 5/20 on matched training-source windows; protocols differ from DINO, so no cross-model ranking.

## Week 5 evaluation suite (2026-12-03)

- [Complete results and seven figures](reports/w5_final/W5_results.md)
- [W5 status and protocol limits](docs/w5_status.md)
- [Core metric CSV](reports/w5_final/all_metrics.csv)

DINO/LeWM: 20/50/100 paired evaluation stages and 360 budget runs per family. JEPA official checkpoint: 20 task-reference cases; LeWM additionally evaluated the same DINO-source 20 cases. 1,460 main run records include repeated budgets and seeds, not independent trajectories. Native timing, resets, representations and stopping differ; results do not establish a strictly fair cross-model ranking. Weights/data/NPZ trajectories stay on the server.

## W6：预测与规划的局部诊断

本轮旨在解释模型对未来的预测与真实执行在哪里不一致。两模型各官方/自训权重完成30窗口/10来源的1/5/10/20步固定动作预测，80条W5闭环轨迹重放匹配；可达参考动作对照分别定位了局部预测代价排序错误和已知候选搜索差距。Probe自身误差明显，物理细节与整条episode的唯一根因仍有限制，不作跨latent数值排名。

[完整报告](reports/week6/README.md)按目的、方法、结果和结论组织；[Gate逐项核验](reports/week6/gate_g6_checklist.json)、[数据审计](reports/w6_data_audit.md)、[研究取舍](docs/w6_research_questions.md)、[运行手册](week6_rollout/RUNBOOK.md)和[核心指标](reports/rollout_horizon.csv)可独立复核。原始权重、数据与大缓存留服务器，Git只保存核心数值、轻量Probe、配置、代码和18组图。
