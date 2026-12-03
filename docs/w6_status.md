# W6 实际验收状态（2026-12-03）

本轮DINO-WM与LeWM的测量、轻量Probe、闭环重放和局部定位实验已完成，全部使用51337服务器既有环境。无需额外LeWM服务器，GPU阶段已结束。

- [x] 两模型官方/自训best固定，配置、checkpoint SHA256和真实步数登记。DINO best9000、LeWM best9500，均来自10000-update训练预算，未冒称完整100epochs。
- [x] 训练/开发Probe为64/16个初始物体配置组；rollout固定30窗口/10来源。逐horizon长度排除、分区和来源代理限制已保存。
- [x] 相同起点、固定真实动作的1/5/10/20步free rollout，teacher-forced单列；120个模型/窗口组合全部有限，首步对齐通过。
- [x] 视觉、proprio、CLS分量及train标准化指标分别保存，不混不同latent排名。视频30fps与模拟器控制10Hz、物理100Hz分别登记。
- [x] 物理位置/周期角度/推杆速度指标与真实状态对照；64组训练、16组开发选参的ridge Probe及共享DINO视觉Probe完成。Probe自身误差明显，已列为结论限制。
- [x] W5两组20案例×2权重=80条闭环动作重放逐步匹配；真实agent/block接触按碰撞body过滤，不混入墙接触。未重新规划、未筛除难例。
- [x] 闭环沿实际动作预测、均值动作响应、来源级第一步误差–成功关联；每后端仅7个来源，关联仅探索性。
- [x] 成败组合选首例；两个权重预测同一实际动作；另以CPU对比已执行首MPC块与可达参考动作的原生预测/真实代价。
- [x] DINO自训validation_000、LeWM官方smoke_010出现预测/真实代价排序反转；DINO官方validation_006存在已知更低预测代价可达候选的搜索差距，达到局部G6诊断要求。
- [x] 完整CSV/JSON、数据manifest、配置、18组PNG/PDF/SVG和图审计已整理。18图均有新鲜的版式/字体/碰撞核验；案例没有伪造误差棒。
- [x] C部分已补全为目的、方法、结果、结论及研究取舍：复用720条W5记录检查预算配对变化；对首次接触事件统计有效/排除数量；按7个来源计算误差–成败关联及删一来源敏感性。补充计算均为CPU，未新增训练或规划评测。

**G6边界**：两个后端均已完成局部预测/搜索定位；未证明任何机制是整条失败episode的唯一根因，不宣称严格跨论文机制排名。历史长度受控消融仍为P2后续研究，本轮仅讨论，不更改固定checkpoint输入设定。

核心入口：[完整报告](../reports/week6/README.md)、[失败定位](../reports/w6_failure_analysis.md)、[数据审计](../reports/w6_data_audit.md)、[运行手册](../week6_rollout/RUNBOOK.md)、[预测/读出代码说明](w6_prediction_metrics.md)。

## Gate G6 交付核验

最终逐项证据见[gate_g6_checklist.json](../reports/week6/gate_g6_checklist.json)。DINO与LeWM分别通过局部诊断，跨模型验收指两套证据均已补齐，不指严格公平排名。

固定清单另提供`data/manifests/w6_rollout_*.json`验收入口，与原canonical案例完全一致，包含长度筛选及排除ID。完整推理结构、原始DINO配置、实际测量覆盖项和动作归一化保存到`configs/rollout/`。根目录`reports/probe_metrics.csv`汇集208行真实/预测读出结果；开发集baseline仍在`reports/week6/probe_metrics.csv`单列。短离线补充未运行，80条短闭环诊断单列，不伪装完整20步。

核心归档已推送后执行缓存精简：保留池化特征和逐步误差，释放约1.0 GiB。CPU重建288行horizon汇总、8640行逐窗口记录及16行Probe开发集baseline，数值差异均为0；完整回执见[cleanup_result.json](../reports/week6/cleanup_result.json)。208行统一Probe表包含该16行baseline及192行评测真实/预测编码结果。
