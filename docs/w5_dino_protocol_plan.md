# W5 DINO-WM 实验协议草案

日期：2026-12-02。状态：依据服务器实际文件核查后的规划；未启动新增训练或评测。LeWM 修复期间只推进 DINO-WM。

## 证据和当前结论

项目根目录：/autodl-fs/data/data/IN-WM。

- week5_dino/{worker.py,run.py,make_cases.py,summarize.py} 已驱动 smoke/validation/formal 配对评测。ModelAdapter/PlannerAdapter 为薄封装，尚未成为主执行通路；EpisodeRunner 的职责分布在 run.py、worker.py 和上游 PlanWorkspace。
- runs/week5_dino/{smoke,validation,formal}_mpc3_v1 分别有 20/50/100 对有效记录；成功数为官方 15/45/87，自训 14/42/76。初始和目标状态配对一致。
- 正式报告名称为 custom_bounded_mpc_v1；权重来源为 official-pretrained / self-trained-10000-updates。官方权重在自定义三轮协议中的结果不能标为完整官方协议复现。
- 自训实际 hydra.yaml：batch 8，DINOv2 ViT-S/14 冻结、无 decoder、图像和 4 维 proprio；不是纯 image-only。旧 experiment_plan.yaml 的 batch32/累积4是准备计划，不能当实际运行配置。
- 官方配置有 decoder，自训无 decoder；历史耗时包含规划、模拟器评估和可视化开销。不能将该耗时差直接归因于世界模型机制。
- 当前 CEM 会用真实模拟器评估中间均值动作，并根据成功提前退出。这是上游保留的评测辅助机制，应显式记录 simulator_assisted_early_stop=true，区别于不调用真实环境做候选评估的部署规划。
- 21 条验证轨迹按来源划为 7/7/7 条，再选不同窗口；170 个窗口不是170条独立轨迹。formal 已查看结果并分析具体失败，针对这些案例调参后的再测属于探索性结果。

## 冻结对象与版本

保留 v1 原始目录、清单和统计。v2 新增字段/计时/协议不能覆盖 v1，也不能把旧的含评估耗时改名成纯规划时间。

冻结 checkpoint/hash、代码版本、真实训练配置与预算、环境/控制频率、图像与proprio字段、归一化、动作边界、目标构造、成功判据、模型/案例/规划三个seed、计数定义。新实验使用明确的ID、split、protocol_id、预算和输出目录。

模型、案例和规划器版本独立编号。先固定当前10000-update权重做诊断；未来完整100epochs生成新模型版本，复用已冻结协议另列结果，不能覆盖旧行。

## 实验矩阵与顺序

| ID | 问题/设置 | 优先级与下一步 |
|---|---|---|
| D0 | 官方权重和自训权重在现有三轮协议的 ID 规划 | 已完成v1；补结果表、按轨迹统计和计时边界 |
| D1 | 完整适配层、JSONL、实际动作时间尺度和轨迹 | P0，先补工程证据，不重跑全部v1 |
| D2 | 单一固定模型 baseline CEM vs 强CEM | P1，优先诊断；validation 上固定20个分层窗口、3个planner seeds；先仅把候选300改600，精英30/迭代30/MPC3等不变；官方和自训分开报告 |
| D3 | 固定预算 success–model-calls/seconds | P1，沿用D2；先候选100/300/600，精英30、迭代30；改变预算带来的结果是独立运行，不能截断最终曲线冒充低预算运行 |
| D4 | 1/5/10/20模型步的free rollout误差 | P0，官方和自训同真实动作，只初始化一次不teacher force；模型一步=5个基础控制步，分别5/25/50/100控制步；使用满足最长历史及未来长度的同一批窗口，长度不足列排除统计，不截短冒充20步 |
| D5 | ID vs 初始条件OOD规划 | P0，先定义train-only参考分布、dev阈值、可达目标；分别报告位置/角度/接触几何变化；不混入视觉或动力学变化，不将原val天然视为OOD |
| D6 | 风险/支持度能否预测误差与失败 | P1，先做相关性/分层诊断；仅train/dev拟合和选参数。单个确定性checkpoint不能直接产生有效ensemble分歧 |
| D7 | 固定模型原始CEM vs 风险规划 | P1，在D6有证据后执行；保持模型、动作空间和任务预算相同，额外风险计算单独记时计调用 |
| D8 | 数据覆盖30% vs100% | P1，后续新训练；按episode抽样，明确固定更新预算或固定epochs主比较，另记样本呈现次数，避免将数据量和训练量混在一起 |
| D9 | DINO/LeWM共同协议、JEPA参考、跨环境 | 后续恢复；当前只保留接口和登记位置，不标为完成 |

仅自训成功的13例可作为诊断展示，但不能只在此集合估计规划器改进幅度；主诊断集合应独立于成功标签预先按来源轨迹和起点分层选择。增加预算救回失败支持优化不足假说，未救回也不能证明模型必然错误。

## 工程补齐验收

1. ModelAdapter明确接收原始观测或已预处理观测，predict_next明确历史embedding上下文；返回字段、时间索引和device一致。把适配器接入实际执行通路，避免只有类名存在。
2. PlannerAdapter返回动作及结构化预算统计。EpisodeRunner独立负责reset、目标重建、seed、执行、终止和轨迹保存；保留官方路径作为回归参考。
3. JSONL保留旧字段，新增版本化plan_time、model_calls对象、train_seed/episode_generation_seed/planner_sample_seed、position_error、angle_error_deg、score定义和终止信息。缺失值留null并给原因。
4. 分开记候选rollout调用、predictor批调用、候选序列、encoder调用、模拟器rollout/控制步；同一“model call”不能混指不同工作量。记录CEM内部评估和最终评估。
5. 时间分为cold-start/model-load、planner-total、model-inference、simulator-eval、render-video、final-eval；明确包含关系，CUDA同步和预热范围。保留v1的plan_and_final_eval_seconds。
6. 轨迹同时保存归一化模型动作、反归一化基础环境动作、实际状态、时间索引和目标哈希。steps定义为选定规划轨迹的执行控制步，不能代表优化过程中全部模拟器计算量。
7. 环境状态差用于评测/训练probe，不能作为新增特权输入喂给模型或规划代价。现有proprio与物体真实状态分开声明。官方simulator-assisted早停机制单独列出。

## 时间、输入和成功判据

现有配置frameskip=5、horizon=5、每轮MPC执行5个模型步，对应25个基础控制步；三轮上限75个基础控制步。基础控制步与内部物理子步分开记录，秒数以实际控制频率核验，不用视频fps换算。

成功沿用现有wrapper：agent与物体四维位置联合误差<20，角度误差<pi/9。连续报告position_error和angle_error；全7维state_dist含速度，不能视为coverage或成功判据。新增coverage只能独立定义并单列，不替换官方成功定义。

## 统计、测试隔离和资源

- 当前formal_v1可保留为已报告基线；不再用它选超参数。新方法最终确认应在参数冻结后生成新的封存集合，优先增加独立轨迹；若条件只允许原7条轨迹的新窗口，必须声明仍共享来源，不能宣称全新独立test。
- 给出逐窗口成功率，同时给出逐来源轨迹结果及配对差异。置信区间按轨迹分组处理；每组仅7条轨迹，区间和泛化结论都有限，不用朴素独立Bernoulli区间掩盖依赖。
- D4 latent误差只做同模型/同表征内比较。共享且完全相同的冻结DINO表征可作为明确声明的共同视觉指标；物理state/probe误差另报告，角度使用周期处理，位置与速度分开。
- D5通过验证动作回放/合法采样确认目标可达；固定OOD生成器、难度维度和阈值后再生成封存测试。不根据哪个模型失败来定义OOD。
- v1 formal仅规划及最终评估合计约6.44 GPU小时，另有进程加载开销；D2/D3先跑小批实测吞吐，不直接按候选倍数承诺总时间。不并行挤占同GPU造成计时混淆。

## 输出落点（实施时）

- configs/w5_dino_protocol_v2.yaml：冻结机制、预算、seed、metric schema。
- configs/experiment_registry.yaml：保留原JEPA条目，新增DINO模型/运行登记，不覆盖。
- data/manifests/dino_wm/：保留现有数据清单；新增case provenance/OOD划分及版本。
- docs/data_contract.md：追加DINO v2适配、proprio、动作和时间契约。
- docs/w5_dino_results.md：v1结果、探索性分析、结论边界。
- benchmarks/dino_planner_budget.md：硬件、计时范围、预算曲线。
- week5_dino/：适配器、runner、统计与命令脚本。
- runs/week5_dino/：新增D2/D3/D4/D5独立目录，原始大视频/日志留服务器，GitHub保留核心代码/配置/清单/指标/note。

执行顺序：冻结v1并补文档 → D1 → D2/D3 → D4 → 定义并实施D5 → D6/D7 → D8。新训练、跨模型和跨环境实验单独排期。
