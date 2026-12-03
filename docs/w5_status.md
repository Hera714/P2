# W5 工程与实验验收

2026-12-03。DINO-WM、LeWM、JEPA-WM 的本阶段运行及核心统计已完成；共1460条主实验运行记录，包含重复seed/预算，不是1460个独立测试轨迹。工程preflight不计入。

- [x] ModelAdapter：三后端按原生张量契约提供编码、预测、rollout和checkpoint加载；不伪装为完全相同输入张量。
- [x] PlannerAdapter：保留原生模型代价与求解机制，记录候选、rollout/predictor/decoder批调用及规划时间。
- [x] EpisodeRunner：固定案例/seed/目标/执行频率，保存状态与动作轨迹；当前全部核心JSONL保留。
- [x] success、score/coverage缺失原因、steps、plan_time及scope、model_calls、可得终止标记与failure_reason。原生不提供的字段留null，不据成功猜测终止。
- [x] DINO和LeWM 20/50/100案例评测；实际来源与训练隔离限制见结果报告。LeWM来源episode不重叠，但其训练采用clip-level划分，不能冒称独立训练外测试。
- [x] 官方机制与自定义执行协议分开标识；DINO replan25控制步、预算75；LeWM基线replan25、预算50，共同任务补测预算75；JEPA native replan30、尾部15、预算75、done_at_succ=false。
- [x] JEPA参考行标记official-pretrained / different-training-data。此标记说明训练来源不可控，不证明数据完全不重叠。
- [x] DINO/LeWM固定预算：20开发窗口×3planner seeds×2权重×10/30/60迭代上限，各360次；候选300/精英30不变，实际预算点及分组区间见图。
- [x] 同模型baseline与更强CEM配对变化：DINO自训净增1/60、官方无变化；LeWM自训净减2/60、官方无变化。不同seed结果不能当额外独立来源轨迹。
- [x] 速度差异边界记录：不能把不同token/预测粒度、候选序列长度、decoder、模拟器调用或计时范围造成的差异归因于预测机制。

## Gate G5 解释

各后端加载、规划、固定目标、逐案例追踪均已有实际运行证据；DINO/JEPA重复同案例初始/目标一致，LeWM同协议内部两权重的实际初始/目标一致。跨模型仍仅为任务级参考：同来源窗口不保证跨模拟器reset完全相同，且早停与执行机制不同。G5工程验收不代表已实现严格公平三模型比较，不代替W6的物理预测误差研究。

## 核心结果和统计

- 完整报告：[W5_results.md](../reports/w5_final/W5_results.md)。附全部成功率、95%来源分组区间、时延分位数、MPC、调用量、score/误差和失败原因。
- 数据：[all_metrics.csv](../reports/w5_final/all_metrics.csv)、[metrics.json](../reports/w5_final/metrics.json)。
- 每个原始运行目录保留episodes.jsonl、provenance/config、配对检查；每案例大轨迹留服务器，GitHub不上传权重/数据/视频。
- 图来自实际数据，不拟合或虚构预算点；七张PNG/PDF/SVG含误差棒。分组bootstrap 5000次，seed20261202。DINO每组仅7来源，区间及泛化判断有限。

## 速度与机制的混淆

DINO/JEPA使用DINOv2 patch表征；LeWM预测CLS状态embedding，encoder本身仍处理图像patch。history、预测视野和特征维度也不同。候选同为300不意味着FLOPs相同。

DINO v1计时包含最终评估；v2累计planner时间含内部模拟器评估及绘图。LeWM只计同步CEM.solve，排除policy预处理/环境执行；JEPA包括每轮image decoder且不成功早停。以实际GPU/精度/配置元数据和scope解释成本，只在固定模型、任务和范围下解释预算收益。严禁以当前秒数直接宣称某预测机制更快。

## 复现与存储

项目代码和命令默认服务器根目录`/autodl-fs/data/data/IN-WM`，各仓库代码位于external/；GitHub快照分别命名dino_wm、le_wm、jepa_wms，需按文档恢复目录/环境/缓存及权重。不是clone后无依赖直接运行。

新增代码含DINO v2计时、LeWM单案例/预算/共同任务转换、JEPA本地缓存和断点续跑。JEPA早期五字段解包与decoder文件名问题已修正，Github瞬断后3个成功案例保留并从第4例续跑；修复及失败日志可追溯，不把执行异常算作模型失败。

清理在核心归档推送之后进行，仅针对列出的成功评测中间视频、图片、目标pkl和重复日志。权重、数据、state/action trajectory.npz、数值JSON/JSONL、配置、报告图与失败日志保留。W6–W10不在本提交中新增运行。
