> Historical preparation/protocol snapshot. GPU execution is now complete; current status and limits: [w5_status.md](w5_status.md).

# W5 DINO-WM / JEPA-WM：剩余任务与验证状态

2026-12-02。保留既有 v1 结果，不重新命名历史计时，不启动新的 GPU 工作。

## 已有和 CPU 可完成部分

- DINO-WM v1 已完成20/50/100对案例；核心结果已归档并推送。状态/动作轨迹保留在服务器。
- v2 将 ModelAdapter、PlannerAdapter 与 EpisodeRunner 接入实际规划入口，仍调用上游 CEM/MPC/环境评估。新 JSONL 含 plan_time/model_calls 对象、位置/角度误差、seed/目标哈希和缺失字段原因。
- v2 每次模型rollout边界同步CUDA以计时；开销与v1不同。因此预算曲线需要新的v2 baseline，不混用旧时间。planner计时仍包含上游中间模拟器评估及绘图；另外记录内部评估及候选模型rollout时间。
- 增加完整来源轨迹分组bootstrap、P50/P95时延、实际调用及候选序列统计。只有7条来源轨迹/集合，区间是有限来源上的描述性统计；不宣称总体泛化保证。
- 固定预算方案：validation中按来源episode轮流选20窗口，不按成败筛选；planner seed offsets=0/100000/200000；候选300、精英30、MPC最多3轮，只改变CEM最大迭代10/30/60，其余机制不变。共9组、每组40案例，总360单案例评测。此前300候选观察占用约24GiB/32GiB，故将草案的增加候选数改为增加迭代，控制峰值显存而不删除机制。先GPU preflight，再决定执行预算；独立预算运行不能用同一条成功轨迹事后截断替代。
- JEPA环境已定位：34354服务器，文件盘envs/jepa_wms。使用现有官方checkpoint及image decoder，state decoder按此前用户确认关闭，不去掉迭代解码机制。
- JEPA参考任务沿用同一来源窗口和seed，goal_H从6改5以回放25基础动作；执行预算从原生30改为75基础控制步以与DINO三轮上限对应。保留H6、精英10、执行6模型步、done_at_succ=false等native机制。必须标为 task-aligned / different-planner-protocol，而不是完整官方协议或严格公平排名。
- JEPA模型标记 official-pretrained / different-training-data；这一标签是训练来源不可控的可比性警示，并不声称已证实所有数据完全不同。
- JEPA记录native done，但其语义合并终止/时限，因此env_terminated留null并注明原因。DINO上游不返回终止标记也留null。连续coverage缺失不伪造，位置和角度误差单列；JEPA累计环境reward不与DINO状态距离混为同一score。

## GPU 运行后才能验收

1. 新适配器与runner实际模型加载、规划、轨迹反归一化及重复reset/goal验证；CPU测试不能替代。
2. JEPA图像decoder和模型缓存完整性、75步时限、实际replan频率、计数正确性；与DINO检查实际状态差，存在差异则禁止严格配对排名。
3. JEPA先重复单例，再扩展smoke20参考；validation/formal是否扩展由smoke成本和参考价值确定，不自动启动96例官方评测。
4. 实际baseline与更强CEM和多预算曲线，额外耗时、显存及失败规模。
5. 报告小来源数CI边界；各预算的同模型对照需相同案例和seed。候选rollout、predictor批调用、额外均值rollout、decoder和模拟器调用不是同一种model call，更不等于FLOPs。

## 运行顺序

先在51337运行DINO preflight；在34354运行JEPA preflight。均使用新输出目录，终端显示逐案例和规划轮次。检查后再运行budget_suite和JEPA smoke20。所有机制改动均单列协议，不以节省资源为由静默删除官方配置。

原方案中统一接口不是要求不同仓库张量维度完全相同：DINO predict_next接收已融合latent历史，JEPA predict_next接收原生编码context和单步动作。Adapter明确契约，不伪装相同张量输入。
