=== LeWM 官方评测完成（2026-11-30 10:44）===
- smoke（num_eval=2）：success_rate=100.0%，evaluation_time=8.50s，wall=234s；输出 env_0/1.mp4 + pusht_results.txt。
- 正式（num_eval=50，README 默认）：success_rate=92.0%（46/50），evaluation_time=100.51s，wall=354s（其中数据加载~230s）。
- CEM solve time（首次/第二次打印）：30.31s / 6.98s（冷启动含编译 vs 热态）。
- 关键：GPU 于 11-30 恢复（RTX 4080 SUPER 32G，驱动 595.91，torch 2.14.1+cu130 cuda=True）。
- 规划参数：horizon=5 / receding_horizon=5 / action_block=5(frameskip) / eval_budget=50 / goal_offset=25；CEM num_samples=300 / n_steps=30 / topk=30。
- 产物归档：/autodl-fs/data/data/IN-WM/lewm_storage/runs/w2_lewm_official/{smoke,official}/ 各含视频+pusht_results.txt+运行日志。
- eval 输出目录为 $STABLEWM_HOME/pusht/（不是 checkpoints/）：cfg.policy=pusht/lewm 的父目录。
