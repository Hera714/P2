# Week 3 JEPA-WMs deliverables

- `RESULTS.md`: one Push-T planning episode, including the observed failure and the explicitly disabled state decoder.
- `train_config.yaml` and `image_only_eval.yaml`: the actual training and planning configurations. `official_pusht_config.yaml` is the upstream planning reference.
- `metrics/step_metrics.jsonl`: 200 step losses and the one resumed update; timestamps are included. `checkpoint_verification.json` records the saved tensors' finiteness. `eval_cases.json` contains candidate common cases; cross-simulator equivalence is not established.
- `scripts/`: training and resume wrapper, planning wrapper, verification and data-contract audit scripts. Historical scripts contain original server paths and may require local path changes before rerun.
- The related fairness/data contract is `docs/data_contract.md`; throughput and gate caveats are in `benchmarks/throughput.md`; the experiment registry is `configs/experiment_registry.yaml`. The episode provenance files are `data/manifests/`.

Weights, raw datasets, environment directories, intermediate logs, videos and plotted artifacts are intentionally not included. Recorded absolute paths refer to the original AutoDL server. `step_metrics.jsonl` is retained as the compact evidence for the 200-step finite-loss gate, not as a full raw log.
