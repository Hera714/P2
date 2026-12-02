# Week 5 DINO-WM 评测封装

状态：smoke 20、validation 50、formal 100 对案例均已完成。核心结果见 reports/reproduction_fidelity.md、reports/dino_w5_metrics.csv 及 runs/week5_dino/。后续新实验仍须独立验证。

使用现有 `plan.py`、`CEMPlanner`、`MPCPlanner`、`PlanEvaluator`，没有替换规划算法；`worker.py` 中的 ModelAdapter/PlannerAdapter 是薄封装，目前主评测仍由官方工作流驱动。每案例独立进程，固定数据轨迹、偏移、环境随机种子及 CEM 种子。目标按官方动作回放重建；配对模型输出的初始与目标状态需比对，若不一致不得当作配对结果。输出还包括原始目标文件、轨迹、console 日志、完整规划配置和 checkpoint 哈希。

清单来自 `pusht_noise/val` 的 21 条轨迹，每个 split 分配互不重叠的 7 条轨迹，然后选择不同窗口，分别得到 20、50、100 个案例。同一轨迹的不同窗口存在依赖，不能把 100 个窗口视为 100 条独立轨迹来计算置信区间或泛化结论；可报告窗口指标及按来源轨迹分组的统计。未承诺覆盖更多独立样本。

默认 CEM：候选 300、精英 30、优化最多 30 次，保持提前停止；每次 MPC 执行 5 个模型步，具体环境原始步数还乘训练配置 frameskip。`max-mpc=3` 是自定义有界协议；`0` 是官方无限上限，可能长期运行。规划耗时包括最终环境评估和视频等开销，不是纯模型前向时间。`cem_rollout_calls` 只计 CEM 候选模型 rollout，不计 CEM 内部和最终的模拟器评估；`candidate_sequences` 是实际送入这些调用的候选序列数；`predict_forward_calls` 是这些 rollout 中 predictor 的调用次数，不代表逐样本调用次数。`cem_optimizations` 是启动 CEM 的次数，实际迭代可按单案例的 `cem_rollout_calls` 查看（每次一条环境轨迹）。

上游接口没有直接返回 env terminated 或连续 coverage，因此分别为 null；额外保留官方 `mean_state_dist`，不能当作 coverage。轨迹中的 actions 是上游规划器的归一化模型动作；不能直接视为环境原始动作。失败结束案例标记预算内未成功；脚本异常则标记 execution_error 并停止。避免覆盖已有结果，重新运行请使用新输出目录。当前不支持中断后自动续跑。

规划器预算比较应固定模型、案例和硬件，分别运行默认配置和更强 CEM，记录真实耗时/调用量后绘制 success–seconds/model-calls；这属于自定义实验。跨方法速度差异须同时记录 token、候选数、预测长度、GPU 和计时范围。JEPA-WMs 是独立仓库，第三参考行尚未接入，须在其专用环境下单独完成适配并标注不同训练数据。

检查点布局：run.py 的 MODELS 指向服务器 runs/reproduction/dino_pair_v1/models；其下必须有 outputs/official 和 outputs/trained，分别链接到含 hydra.yaml 和 checkpoints/ 的模型目录。权重不包含在仓库中。
