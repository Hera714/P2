# Visual Latent World Models for Robust Goal-Conditioned Planning

> **中文名称：** 面向鲁棒目标条件规划的视觉潜在世界模型研究
>
> **文档类型：** 独立简历项目 / 算法复现与研究实践执行手册
>
> **版本：** v1.1（2026-11-25，补充服务器资源约束与忠实复现原则；论文与仓库信息沿用 v1.0，执行前另行核验）
>
> **周期：** 10 周核心路线（建议每周 12–18 小时的有效学习/开发；训练时间另计）
>
> **主要环境：** Push-T；**备选/拓展环境：** PointMaze、Two-Room（跨环境结果不作未经控制的直接性能排序）
>
> **硬件基线：** 全部实现、数据处理、训练与评测在租用服务器完成；目标为用户拟租的 RTX 3090 / 4090 类服务器、可用显存 48GB，磁盘总预算不超过 100GB；租用前核验实际单卡显存与磁盘配额。本地 RTX 5060 Ti 16GB 仅作远程连接、阅读与轻量成果查看
>
> **核心论文：** DINO-WM（ICML 2025）、LeWorldModel（2026 预印本）、JEPA-WMs（2025 arXiv / 2026 修订论文及官方实现）。

***

## 执行约定（2026-11-25 用户确认，优先于下文资源取舍建议）

### 服务器与资源验收

- 后续项目实现统一在服务器进行，不在本地下载完整数据、部署训练环境或运行训练。服务器系统、GPU 型号/数量、每卡显存、CPU、RAM、CUDA/驱动、可用磁盘与持久化方式以租用后的实测为准。
- “3090 / 4090、48GB 显存”是待核验的租用目标，不由型号名称推断可用显存；逐卡记录显存，不能将多卡显存合计直接当作单进程可用显存。以平台说明与 `nvidia-smi` 输出确认实际配置，再选择匹配的官方运行方式。
- 磁盘预算不超过 100GB，并将系统/环境、下载缓存、压缩包与解压副本、数据、权重、优化器状态、日志及视频同时计入。下载前核对实际文件大小与解压空间，至少预留总配额的 15% 作为运行余量；无法容纳时暂停该阶段，讨论外部归档、调整资源或顺序执行。
- 优先采用按阶段准备数据和环境、避免重复下载/解压、共享只读原始数据、限制可再生成缓存与视频的方式节省空间。清理前核对归档与哈希，不擅自删除原始实验记录、必要 checkpoint 或尚未备份的结果。远程持久化与归档目的地待确定。
- 大规模训练前分别运行 100–200 step 和少量规划 episode，实测峰值显存、吞吐、磁盘增长及 checkpoint 大小，据此估算完整原配置的成本；不预先保证 48GB 显存与 100GB 磁盘足以覆盖所有阶段。

### 忠实复现与变更边界

- 遵照原计划推进。P0/P1/P2 表示执行顺序与依赖关系，不表示可以自行删除 P1/P2；有时间时均纳入尝试清单。尚未开展的内容保留为待办，并说明原因。
- 忠实复现阶段以对应论文、官方代码、匹配权重及锁定 commit 的配置为依据；先查清完整机制和实际 merged config，再运行。保留原有损失与正则、编码器/预测器结构、动作条件、历史帧、分辨率、时间采样、训练预算、规划与评测设定。
- 不得为省显存、存储或时间，擅自删除 decoder/正则/状态输入、缩小模型、降低分辨率、缩短 horizon、减少数据或训练预算、减少 CEM 候选/迭代、改用替代数据等，再将结果称为忠实复现。原论文明确的标准分支仍须说明所选配置及依据。
- Smoke test、小样本下载、短训练仅用于排错和资源测量，单独标为调试；通过后回到完整目标配置，不能替代正式复现和验收。
- 优先通过顺序执行、缓存管理、数据路径管理及官方支持的运行方式适配资源。梯度累积、AMP、分块计算等也不默认等价，须核对数值与优化语义并记录；涉及实验设定或结果含义的变化，先向用户说明具体改动、原因、影响和替代方案，经确认后实施。
- 资源不足时先报告测量证据并共同决定调整资源、延长时间或采用明确标注的变体，不自行交付简化版。忠实复现、统一协议实验与研究改进分别记录，任何改动均保留配置差异。
- 十周是阶段安排参考，实际进度按 Gate、实测资源及学习情况调整，不以赶进度为理由跳过复现机制或实验。第 10.1 节六周压缩路线仅供未来用户明确选择，目前不启用。

## 使用说明：清单、优先级与完成标准

- `[P0]` **必须完成**：决定这个项目能否形成完整、可信的简历经历。优先完成，其他任务按依赖与可用时间继续推进，不自动删除。
- `[P1]` **建议完成**：提升研究质量、技术深度和简历说服力，按资源与时间安排尝试，调整范围需与用户确认。
- `[P2]` **探索拓展**：研究潜力高，但不应影响主线交付。
- `[原文已做]` 对应论文已经进行了类似实验；学习与验证为主，**不要当作独立创新**。
- `[工程规范]` 为提高可复现性和比较有效性而制定的项目规范，并非某篇论文的原始要求。
- `[待验证假设]` 本项目拟研究的问题，尚不能当作事实或预期一定成立。

每周设一个 **Gate（阶段闸口）**：只有通过上周的必要验收，才建议增加下周的算力和实验复杂度。实际数据、模型仓库、软件版本变化时，优先使用仓库当前代码与论文附录，记录 commit / 配置差异。

## 0. 一页项目总览

| 项目维度 | 最终确定的内容 |
| --- | --- |
| **任务** | 从离线图像–动作轨迹学习动作条件潜在动力学，使用目标图像指导 CEM/MPC 规划，在模拟环境中执行并测量成功率。 |
| **核心问题** | 在**离线状态–动作数据覆盖有限**时，世界模型在未见初始条件或动作分布上的多步预测是否不可靠？这种不可靠性如何影响真实环境中的规划结果？ |
| **目的** | 掌握两条视觉世界模型路线的训练与规划，建立可靠的分析协议，在失败证据支持下尝试降低分布外规划失败。 |
| **模型定位** | DINO-WM（冻结 DINOv2 特征，独立训练动力学预测器）与 LeWM（从像素端到端训练）为 P0；JEPA-WMs 官方权重为 P1 强参考，不以完整重训为目标。 |
| **主要基准** | Push-T：视觉目标到达、物体推送与接触动力学；使用同一批固定测试初始条件/目标进行配对比较。 |
| **研究链条** | 独立复现 → 统一评测 → OOD/数据覆盖诊断 → 判断失效机制 → 选定候选方法 → 受控验证。 |
| **预期成果** | 两个自行训练的 Checkpoint、一套有文档的评测接口、正式实验结果、失败案例/执行视频、一个有证据支持的扩展研究实验、GitHub README 和可审计配置。 |
| **不承诺** | 不承诺一定优于原论文、一定提升 OOD 成功率，也不将“复现多个仓库”误称为新方法。 |

### 0.1 预期效果分三个层级

**Level A — 必达（达到即可形成合格独立项目）**

- [ ] `[P0]` DINO-WM、LeWM 各有**自行训练**的模型权重，记录数据来源、训练配置、日志及训练中断/恢复方式。
- [ ] `[P0]` 这两个模型均能在 Push-T 上进行**目标条件规划**，输出真实模拟器执行轨迹，而不只是 latent/pixel 预测视频。
- [ ] `[P0]` 与官方预训练权重做**同仓库、同评测协议**的复现检查；对差距作原因分析，而非直接声称结果一致。
- [ ] `[P0]` 完成统一的 ID/OOD、短期与长期预测、规划成功率和规划时延测评。
- [ ] `[P0]` 最终能回答至少一个具体问题：**哪种分布偏移导致了什么类型的预测/规划失效？**

**Level B — 推荐（高质量算法项目）**

- [ ] `[P1]` 对至少一个模型进行数据覆盖控制实验（例如训练 episode 的 30% 与 100%，保留相同测试集）。
- [ ] `[P1]` 研究预测风险信号与真实误差/规划失败的关联，并设计**一个**受控改进方案；报告负面结果也合格。
- [ ] `[P1]` 最终结论对应≥3 个评测随机种子/配对测试集；对主要训练对照视预算进行多训练种子复验。

**Level C — 可选（有进一步研究潜力）**

- [ ] `[P2]` 加入第二环境 PointMaze/Two-Room，验证机制是否依赖 Push-T。
- [ ] `[P2]` 加入 object-centric/state-based 表征或自适应 Horizon 等第二种机制；前提是不模糊主结论。

### 0.2 明确项目“不做什么”

1. **不**从头训练 DINOv2 或 JEPA-WMs 论文的多卡大模型。
2. **不**把 DINO-WM/LeWM/JEPA-WM 原论文中已经做的简单优劣比较称为研究创新。
3. **不**把三方官方 Checkpoint 的分数直接作为相同训练数据下的表征对照（数据、历史帧、额外状态、训练和规划参数可能不一致）。
4. **不**以像素重建效果作为主要成果；decoder 只在必要的可视化或状态诊断中引入。
5. **不**直接假定 Ensemble 方差能够代表可靠不确定性，须先做校准/相关性检验。
6. **不**将 OOD 视觉颜色变化、动力学参数变化和训练动作覆盖不足混为一种泛化现象。

***

# 一、项目依据与研究定位

## 1.1 三条路线为什么需要？

| 路线 | 原论文研究了什么 | 在本项目中的作用 | 复现范围 |
| --- | --- | --- | --- |
| **DINO-WM** | 使用冻结 DINOv2 Patch 特征预测动作条件未来 latent，用 CEM 实现视觉目标到达；已有特征与泛化实验。 | 学习“冻结预训练视觉表征 + 训练 Dynamics + 规划”完整链条，建立较强参考点。 | `[P0]` 官方 checkpoint 规划 + 独立训练 dynamics + Push-T 闭环。 |
| **LeWM** | 从像素联合训练 encoder/predictor，用潜在预测损失 + SIGReg 约束表示；比较数据效率、潜在结构和规划。 | 学习“端到端 representation + dynamics 联合训练”，形成与冻结编码器不同的路线。 | `[P0]` 官方 checkpoint 规划 + 自行训练 + Push-T 闭环。 |
| **JEPA-WMs** | 系统分析视觉编码器、动作条件（例如 AdaLN）、多步预测、历史上下文与规划器选择。 | 作为**先进参考**，帮助理解什么因素已经被充分实验验证，避免重复已发表消融。 | `[P1]` 官方权重加载、选定 Push-T 评测；不重做大型训练 sweep。 |

<!--editor-kit-table-meta=%7B%22version%22%3A1%2C%22cells%22%3A%5B%7B%22row%22%3A1%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%5BP0%5D%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%20%E5%AE%98%E6%96%B9%20checkpoint%20%E8%A7%84%E5%88%92%20%2B%20%E7%8B%AC%E7%AB%8B%E8%AE%AD%E7%BB%83%20dynamics%20%2B%20Push-T%20%E9%97%AD%E7%8E%AF%E3%80%82%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A2%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%5BP0%5D%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%20%E5%AE%98%E6%96%B9%20checkpoint%20%E8%A7%84%E5%88%92%20%2B%20%E8%87%AA%E8%A1%8C%E8%AE%AD%E7%BB%83%20%2B%20Push-T%20%E9%97%AD%E7%8E%AF%E3%80%82%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A3%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%5BP1%5D%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%20%E5%AE%98%E6%96%B9%E6%9D%83%E9%87%8D%E5%8A%A0%E8%BD%BD%E3%80%81%E9%80%89%E5%AE%9A%20Push-T%20%E8%AF%84%E6%B5%8B%EF%BC%9B%E4%B8%8D%E9%87%8D%E5%81%9A%E5%A4%A7%E5%9E%8B%E8%AE%AD%E7%BB%83%20sweep%E3%80%82%5Cn%22%7D%5D%7D%5D%7D-->

论文与官方实现： [DINO-WM 论文](https://proceedings.mlr.press/v267/zhou25t.html) · [DINO-WM 代码](https://github.com/gaoyuezhou/dino_wm)；[LeWM 论文](https://arxiv.org/abs/2603.19312) · [LeWM 代码](https://github.com/lucas-maes/le-wm)；[JEPA-WMs 论文](https://arxiv.org/abs/2512.24497) · [JEPA-WMs 代码](https://github.com/facebookresearch/jepa-wms)。

## 1.2 已有证据 vs 本项目的研究假设

| 命题 | 性质 | 项目如何使用 |
| --- | --- | --- |
| DINOv2 Patch 表征适合目标条件规划；不同表征会影响结果 | `[原文已做]` | 学习方法，不重复简单 Patch vs CLS 消融。 |
| LeWM 端到端可学习用于预测/规划的潜在表征 | `[原文已做]` | 要自行训练验证；无需再把“是否能学出来”视为创新。 |
| JEPA-WMs 的动作条件设计、多步训练、历史帧及规划器会影响成功率 | `[原文已做]` | 选择合理参考配置；不重做大规模 sweep。 |
| 离线状态/动作覆盖有限可能造成模型外推困难 | `[论文局限 + 既有领域知识]` | 将**数据覆盖变化**作为可操作的研究变量。 |
| 部分世界模型规划失败来自模型错误而非单纯优化器失败 | `[待验证假设]` | 通过固定动作回放和 oracle/模拟器轨迹对照定位。 |
| 某类风险估计能识别高失败概率的候选动作轨迹 | `[待验证假设]` | 必须先检验相关性、排序能力、误报和漏报。 |
| 风险感知规划能改善低覆盖条件下的 OOD 成功率 | `[待验证假设]` | 根据诊断结果再做，不允许先写结论。 |

**重要的已有工作边界**：不确定性感知模型规划不是新发明。PETS（NeurIPS 2018）已使用 probabilistic ensemble 和 trajectory sampling；MOPO（NeurIPS 2020）已研究离线模型误差下的不确定性惩罚。因此本项目的新意（如果成立）只能来自**特定视觉潜在模型与目标条件 CEM 的可靠性诊断、改进机制及严格的实验证据**，不能声称“首次用不确定性约束规划”。

阅读： [PETS](https://proceedings.nips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html) · [MOPO](https://proceedings.neurips.cc/paper/2020/hash/a322852ce0df73e204b7e67cbbef0d0a-Abstract.html)。

## 1.3 任务数学化：你究竟要实现什么？

离线数据包含按 episode 整理的图像/动作轨迹：
$$
\mathcal D=\{(o_t,a_t,o_{t+1})\},\qquad z_t=E_\theta(o_t),\qquad \hat z_{t+1}=F_\phi(z_{\le t},a_{\le t}).
$$

- `E`：视觉编码器；DINO-WM 通常冻结预训练 encoder，LeWM 从像素联合学习 encoder。
- `F`：动作条件动力学预测器，可依赖过去图像/动作形成的历史上下文。
- 训练主目标：使未来 latent 预测与目标 latent 一致；LeWM 还使用 SIGReg 维持表示的非坍塌结构。具体损失形式**遵从原始论文与代码**，不强行给不同模型使用完全相同损失。

规划时给定**当前观测与目标图像**，使用 CEM 搜索候选动作序列：

$$
\mathcal A^*=\arg\min_{A=(a_t,\ldots,a_{t+H-1})} d\!\left(\hat z_{t+H}(A),E(o_g)\right).
$$
执行动作进入真实**模拟器**，获得新观测并根据原论文的执行/重规划频率继续规划。注意 `H` 是模型的**预测动作步长**，不等于模拟器原始物理步数；`frameskip` / action repeat 必须统一记录。

**最终研究链**：

```
Offline image-action episodes
        ├── DINOv2 frozen encoder → DINO-WM dynamics
        └── Pixels → LeWM encoder + dynamics (joint training)
                      ↓
           Predicted latent rollouts
                      ↓
      Goal cost + CEM / MPC planner
                      ↓
        Real simulator execution
                      ↓
    ID / OOD success + failure analysis
                      ↓
  (optional) calibrated risk / data-support method
                      ↓
       Paired ablation + reproducibility
```

***

# 二、开始复现前应先学会什么？

> 原则：**只补项目必需的知识，不重复从头复现已经学过的 V-JEPA / latent dynamics / CEM 基础项目。** 学习通过小练习验收，而不是只看懂术语。

## 2.1 知识与技术前置清单

| 优先级 | 知识/技术 | 学到什么程度 | 最小练习或验收 | 资源 |
| --- | --- | --- | --- | --- |
| `[P0]` | MDP、状态/观测、动作、Markov 假设 | 能区分 latent state 与 raw observation、部分可观测性 | 画清楚图像→latent→动作→未来的计算图 | [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) |
| `[P0]` | 世界模型的 teacher forcing vs free rollout | 识别“使用真值历史”与“自回归输入自身预测” | 计算 1/5/10 步 free-rollout 误差 | [DINO-WM](https://proceedings.mlr.press/v267/zhou25t.html) |
| `[P0]` | ViT、Patch Token、CLS、DINOv2 | 理解冻结 Patch Feature 与位置细节 | 查看输出 token 形状、可视化特征变化 | [DINOv2](https://arxiv.org/abs/2304.07193) |
| `[P0]` | JEPA 预测目标、坍塌与正则 | 解释 latent prediction、stop-gradient/EMA 与 SIGReg 不同路线 | 自己复述 DINO-WM 与 LeWM 的训练目标 | [LeWM](https://arxiv.org/abs/2603.19312) |
| `[P0]` | CEM、MPC、receding horizon | 理解采样、精英选择、重拟合、执行/重新规划 | 在二维 toy dynamics 上实现 CEM | [PETS](https://arxiv.org/abs/1805.12114) |
| `[P0]` | Push-T 任务和图像目标到达 | 弄清目标定义、动作语义、成功判据 | 手动运行环境、记录一次观测/动作/状态 | [DINO-WM 代码](https://github.com/gaoyuezhou/dino_wm) |
| `[P0]` | Python / PyTorch / Hydra | 会追踪 forward、读配置、调 batch/precision | 跑一次 forward/backward+eval+save/load | 3 个官方代码仓库 |
| `[P0]` | 评测统计和复现 | 训练 seed、评测 seed、episode 配对、bootstrap 区间 | 对固定 episodes 输出均值和不确定区间 | [JEPA-WMs](https://arxiv.org/abs/2512.24497) |
| `[P1]` | OOD、covariate shift、action support | 区分外观偏移与动力学/动作外推 | 设计一份不泄漏训练数据的 OOD split | [MOPO](https://arxiv.org/abs/2005.13239) |
| `[P1]` | Ensemble uncertainty、校准、排序 | 区分模型分歧、真实误差、失败风险 | 绘制风险分数 vs 实际误差的相关图 | [PETS](https://arxiv.org/abs/1805.12114) |
| `[P1]` | 状态 Probe 与物理误差 | 不同 latent 空间不直接比较 MSE | 用统一训练协议把 latent 映射到物理状态 | JEPA-WMs state head 资料 |
| `[P2]` | 对象级动力学/因果关系 | 可选未来研究，不是首轮必要项 | 额外设计对象关系特征分析 | [Causal-JEPA](https://proceedings.mlr.press/v306/nam26c.html) |

## 2.2 论文精读顺序与必须回答的问题

### 阅读 0：PlaNet（选读，1–2 小时）

- [ ] `[P1]` 看清 state-space world model、latent transition、CEM planning，知道在视觉世界模型中为什么不必重建像素才能规划。
- **产出**：不超过一页的“为什么需要预测模型 + 为什么需要 MPC”摘要。

### 阅读 1：DINO-WM（核心，先读）

**顺序：** Abstract / Introduction → Method → Planning → Experiments → Appendix 和 README。

- [ ] `[P0]` 理解：为什么冻结 DINOv2？为什么使用 Patch 表征？
- [ ] `[P0]` 理解：历史帧 `num_hist`、动作与 proprioception 如何进入预测器？
- [ ] `[P0]` 理解：离线状态–动作轨迹怎样构造训练样本？预测目标是什么？
- [ ] `[P0]` 理解：CEM 的候选序列、优化步数、planning horizon 和 goal representation 如何定义？
- [ ] `[P0]` 对照原论文记录：表征消融、未见环境配置实验、已报告的局限。
- [ ] `[P0]` 在代码中找到 `train.py`、`plan.py`、`conf/`、相关 dataset 和预测器实现的实际入口。
- **产出**：`notes/dino_wm.md`（任务/输入/输出/训练损失/规划/数据/指标/局限/与本项目关系），并画一张模型流程图。

### 阅读 2：LeWM（核心，第二篇）

**顺序：** Introduction → Model Architecture & Training Objective → Planning → Ablations/Representations → Limitations → README。

- [ ] `[P0]` 解释端到端 encoder + predictor 与冻结编码器路线的本质不同。
- [ ] `[P0]` 推导或复述 `L_pred + λ SIGReg`，了解 SIGReg 为什么用于抑制表示坍塌。
- [ ] `[P0]` 解释为何低维 latent 能提升规划效率，以及可能失去什么物理信息。
- [ ] `[P0]` 对照论文已有的 DINO-WM 比较、数据效率、Surprise 和 OOD/异常分析。
- [ ] `[P0]` 阅读 `jepa.py`、`module.py`、`train.py`、`eval.py` 与 `stable-worldmodel` 依赖。
- **产出**：`notes/lewm.md` + 与 DINO-WM 的模型结构差异表（**差异不是谁更好**）。

### 阅读 3：JEPA-WMs（核心设计参考，第三篇）

**顺序：** Abstract → JEPA-WM family → Design Choices/Results → Planning → Appendix training/eval settings。

- [ ] `[P0]` 阅读并做表：动作注入方式、AdaLN、预测器结构、历史上下文、多步训练、规划器选择。
- [ ] `[P0]` 识别**已经回答过的问题**，防止后续把已有消融写成新研究。
- [ ] `[P1]` 核对其 Push-T 参考权重与 DINO-WM baseline 的官方配置。
- [ ] `[P1]` 找到仓库中 Push-T eval config 与模型加载入口。
- **产出**：`notes/jepa_wms.md`，含“已知结论 / 尚未覆盖 / 可用于本项目的启示”三列表。

### 阅读 4：PETS + MOPO（扩展方法前必读）

- [ ] `[P1]` PETS：Ensemble 预测分歧和 trajectory sampling 分别解决什么问题？
- [ ] `[P1]` MOPO：为何离线 RL 会出现模型外推利用（model exploitation）？风险惩罚的前提是什么？
- [ ] `[P1]` 列出本项目与 PETS/MOPO 的**不同点和重复点**。
- **产出**：`notes/prior_uncertainty_planning.md`，避免错误创新主张。

## 2.3 阅读验收：必须能不看论文讲明白的 10 个问题

- [ ] `[P0]` DINO-WM 的**训练模型**究竟是哪部分？冻结哪部分？
- [ ] `[P0]` LeWM 为什么不是把 DINO-WM 的 encoder 简单解冻？
- [ ] `[P0]` 为什么两个模型 latent MSE 不能直接横向排序？
- [ ] `[P0]` CEM 优化的是动作，还是网络参数？
- [ ] `[P0]` 给定目标图像为什么不需要任务奖励函数也能规划？
- [ ] `[P0]` `frameskip=5` 代表什么？它会怎样影响 Horizon 的实际物理时间？
- [ ] `[P0]` 什么是单步 teacher-forced 误差？什么是 free-rollout 误差？
- [ ] `[P0]` 为什么低预测误差不保证高规划成功率？
- [ ] `[P0]` JEPA-WMs 已经研究了哪些动作条件/多步训练问题？
- [ ] `[P1]` Ensemble disagreement 在什么条件下不能可靠反映真实错误？

***

# 三、复现总策略：两个层次，不混淆结论

## 3.1 Stage A：忠实复现（Fidelity Reproduction）

**目标：证明你能运行和训练作者给出的算法。**

- DINO-WM：使用其官方数据与实现，跑官方 Push-T checkpoint 规划，然后自行训练其动力学预测器。
- LeWM：使用作者 HDF5 数据与 `stable-worldmodel` 框架，跑官方 checkpoint 规划，然后自行端到端训练。
- JEPA-WMs：官方权重运行 Push-T 评测；无需多卡训练。

这一阶段**分别使用原仓库协议**。结果与同论文、同代码/版本相应 checkpoint 对照，不跨论文直接做架构优劣判断。

## 3.2 Stage B：受控机制比较（Controlled Comparison）

**目标：支撑我们自己的研究结论，而不是沿用原论文不同设置下的数字。**

需要尽量一致：

- **训练样本**：同一轨迹集、按 episode 去重与划分、相同数据预算（小样本和全量）及观测/动作定义。
- **输入模态**：LeWM 官方为纯像素规划；如果 DINO-WM 额外使用 proprioception，则应设 `DINO-WM image-only / no-proprio` 主对照；官方完整 DINO-WM 另列为参考，不混在严格公平的主列。
- **帧采样与动作时间尺度**：相同帧率、frame skip、动作重复、最大回合长度。
- **评测**：相同起始状态、目标图像、成功定义、动作约束和最大物理执行步数。
- **规划计算**：至少报告两种协议：**相同 CEM 超参**（候选数/迭代数/预测长度）与**相同计算预算**（墙钟时延或模型调用等效预算）。
- **随机性**：评测 episode 配对；训练 seed 与评测 seed 分开。

**技术风险**：官方 LeWM 的 Push-T HDF5 数据与 DINO-WM 的 `pusht_noise` 数据来源/内容可能不同。要先检查字段、动作范围、轨迹长度、图像定义；必要时将一个共用来源转换成两种 loader。转化必须做动作对齐测试。**若无法完全统一数据，降级为“任务级对比 + 机制分析”，不可声称严格数据公平。**

## 3.3 复现层级和验收标准

| 级别 | 标准 | 是否必须 |
| --- | --- | --- |
| L0 环境就绪 | 依赖安装通过，GPU 前向和模拟器 reset/step 正常 | `[P0]` |
| L1 官方推理 | 官方 checkpoint 可以规划，保存每个 episode 的状态/动作/视频和指标 | `[P0]` |
| L2 自行训练 | 独立训练生成 checkpoint，验证损失下降且可加载规划 | `[P0]` |
| L3 任务效果 | 学到的模型在固定测试集上的成功率高于随机/未训练模型，并与官方 checkpoint 的差距可量化 | `[P0]` |
| L4 机制实验 | 能解释 ID/OOD 结果及至少一种主要失效条件 | `[P0]` |
| L5 方法扩展 | 在严格对照下验证一个预测风险或数据覆盖相关改进 | `[P1]` |

> **不设置未经校验的“必须达到论文 90%”等硬性阈值**。每篇论文评测任务、样本选择和代码版本可能不同。官方 checkpoint 同环境同协议表现，是你自行训练效果的重要参照；未达到时必须报告差距。

***

# 四、算力、存储与实验配置

## 4.1 初始资源预算（工程估算，非官方性能保证）

| 用途 | 本地 16GB GPU | 租用 24–48GB GPU | 初步预算 |
| --- | --- | --- | --- |
| 环境调试、短 rollout、官方模型少量规划 | 可用，依具体实现缩 batch | 也可 | 小于约 10 GPU·h 起步 |
| LeWM 自行训练 | 小 batch / AMP / 积累梯度可尝试 | **推荐** | 先测速，再判断全程；可先预留 15–40 GPU·h |
| DINO-WM 动力学预测器训练 | 冻结 encoder、缩 batch 后可尝试 | **推荐** | 先测速，再判断全程；可先预留 30–100 GPU·h |
| JEPA-WMs 参考模型评测 | 可尝试单任务；依实现调参 | 推荐 | 避免完整多卡重训 |
| 最终 OOD/规划、多种子 | 长批量评测可能慢 | 推荐 | 按 Episode 单次规划耗时测量 |

**预算原则**：先做 100–200 个训练 step 的可运行性测试，记录 `max_memory_allocated`、step/s、数据加载时间；训练时间与费用 = 实测速度 × 实际步数 × 模型/种子数。切勿将上述范围当作确认后的训练时长。

**SSD**：建议先准备 **200GB**，多数据集/原始视频/缓存/多种子时准备 **300GB 以上**。LeWM Push-T 官方压缩包约 13.1GB，DINO-WM Push-T 原始压缩包约 2.8GB；这些**不是解压后体积**。stable-worldmodel 官方的 Push-T 存储基准中，HDF5 版本约为 43.12GB（实际目录和版本需核对），因此下载/解压与临时转换时应预留额外空间，先 `du -sh` 实测。推荐只下载 Push-T；不要第一周就下载 DROID 或大型多环境数据。

## 4.2 固定的实验元数据

每一次运行都保存：

```yaml
experiment_id: dino_pusht_s42_v1
paper: DINO-WM
repository_url: https://github.com/gaoyuezhou/dino_wm
commit_sha: FILL_ME
environment: Push-T
dataset_source: FILL_ME
dataset_version_or_hash: FILL_ME
split_manifest: splits/pusht_split_v1.json
observation: rgb
proprioception: false  # 严格 image-only 对比时
resolution: FILL_ME
history_frames: FILL_ME
frameskip: FILL_ME
action_repeat: FILL_ME
train_seed: 42
eval_seed: 4201
model_checkpoint: FILL_ME
batch_size: FILL_ME
optimizer: FILL_ME
learning_rate: FILL_ME
precision: FILL_ME
planner: cem
planning_horizon_model_steps: FILL_ME
cem_candidates: FILL_ME
cem_iterations: FILL_ME
max_env_steps: FILL_ME
success_definition: FILL_ME
gpu_name: FILL_ME
peak_vram_gb: FILL_ME
```

不要仅凭配置名推断真实参数，必须检查最终 merge 后的配置。保留 `pip freeze` 或等价依赖锁定、模型权重哈希、环境版本与 GPU 型号。

## 4.3 可直接对照的官方命令（示例；执行前核对当前 README）

**DINO-WM**（原始官方仓库）：

```bash
git clone https://github.com/gaoyuezhou/dino_wm.git
cd dino_wm
conda env create -f environment.yaml
conda activate dino_wm

# 官方训练示例先以 PointMaze 验证配置链路
python train.py --config-name train.yaml env=point_maze frameskip=5 num_hist=3

# Push-T：先下载官方 checkpoint，并设置 conf/plan_pusht.yaml 所需路径
python plan.py --config-name plan_pusht.yaml model_name=pusht

# 官方通用规划脚本示例（<model_name> 须替换为真实训练目录）
python plan.py model_name=<model_name> n_evals=5 planner=cem goal_H=5 goal_source=random_state planner.opt_steps=30
```

Push-T 独立训练时应在 `conf/` 中检查具体 Push-T 数据路径、环境配置与输出路径，**不要把上面的 PointMaze 示例直接当作 Push-T 的最终命令**。原仓库依赖较旧 MuJoCo 等，若遇到 ABI/驱动兼容问题，优先隔离到独立 Conda/Docker 环境，不为方便强行升级所有依赖。

**LeWM**（官方仓库）：

```bash
git clone https://github.com/lucas-maes/le-wm.git
cd le-wm
uv venv --python=3.10
source .venv/bin/activate
uv pip install 'stable-worldmodel[train,env]'

export STABLEWM_HOME=/path/to/lewm_storage
# 从 README 指向的 Hugging Face 下载 Push-T HDF5 数据，按官方方式解压并放到 $STABLEWM_HOME
# 视需要先设置 config/train/lewm.yaml 的 wandb 字段
python train.py data=pusht

# 将官方/自训 checkpoint 转成该评估器期望的命名或路径后再运行
python eval.py --config-name=pusht.yaml policy=pusht/lewm
```

**注意**：LeWM 的 HF 权重通常还需要按官方 README 转换为 `_object.ckpt` 形式，才可被 `eval.py` 按对应 policy path 使用；模型权重文件名不能直接替换上述路径。

**JEPA-WMs（P1，权重与评测）**：

```bash
git clone https://github.com/facebookresearch/jepa-wms.git
cd jepa-wms
# 按 README 创建 Python 3.10/ffmpeg 环境，并配置 JEPAWM_DSET/LOGS/HOME

# 仅验证模型加载（需要联网/缓存权重）
python - <<'PY'
import torch
model, preprocessor = torch.hub.load('facebookresearch/jepa-wms', 'jepa_wm_pusht')
print(type(model))
PY

# 确定有效的 Push-T eval YAML 后：
python -m evals.main --fname <eval_config.yaml> --debug
```

该仓库的 `--debug` 是单进程调试入口，并不表示论文完整训练设置。不要在未配置 `evals.separate` 等选项前假设其自动评测可以无缝脱离 SLURM。

官方来源： [DINO-WM README](https://github.com/gaoyuezhou/dino_wm#readme) · [LeWM README](https://github.com/lucas-maes/le-wm#readme) · [JEPA-WMs README](https://github.com/facebookresearch/jepa-wms#readme)。

***

# 五、十周执行路线（总览）

| Week | 学习重点 | 复现 / 实验重点 | 研究问题与产出 | Gate |
| --- | --- | --- | --- | --- |
| **W1** | 世界模型与 CEM/MPC；DINO-WM 精读 | DINO-WM 环境、官方权重、Push-T demo | 原论文技术卡片 + 复现日志 | G1 官方 DINO 可规划 |
| **W2** | LeWM 的联合学习/SIGReg | LeWM 环境、官方权重、规划 | 两路线结构差异表 | G2 官方 LeWM 可规划 |
| **W3** | JEPA-WMs 设计选择；训练配置 | 小批量训练、数据审计、性能测速 | 可复现配置与预算 | G3 训练链路稳定 |
| **W4** | 潜在预测与训练诊断 | 自训 DINO-WM + LeWM，验证 ckpt | 官方 vs 自训差距 | G4 两模型可独立规划 |
| **W5** | 统一评测协议、统计 | 统一 ID episode、规划预算与指标 | 基础模型对照表 | G5 协议可复现 |
| **W6** | 多步预测误差、物理状态 probing | 1/5/10/20 步自由 rollout + 对应预测/规划数据 | 误差与失败关系 | G6 有可解释的错误测量 |
| **W7** | OOD 与离线动作数据覆盖 | 初始状态 OOD、观测扰动、训练数据覆盖 | 泛化/失败热力图 | G7 有明确失效条件 |
| **W8** | PETS/MOPO；风险估计诊断 | 构造分歧/支持度评分，先验证再调规划 | 选定方法或放弃方法的证据 | G8 风险信号有效或决定替换 |
| **W9** | 方法改进设计与受控消融 | Risk-aware CEM / Data-support-constrained CEM（二选一） | 原始 vs 改进对照 | G9 结果可靠、无泄漏 |
| **W10** | 科研报告与工程复现 | 配对统计、最终图表、视频、README | GitHub + 报告 + 简历素材 | G10 可交付 |

> **弹性原则**：W3–W4 训练不稳定时，先完成模型可规划；W7 没有发现风险信号时，W8–W9 改为“负面机制结果 + 改进问题重定义”，不能为了项目标题强行宣称提升。下文所有 Week 都分别列出**先学/阅读 → 复现实施 → 拓展研究 → 验收**。

***

# 六、逐周详细 Task Checklist

## Week 1 — DINO-WM：理解目标条件规划并跑通官方基线

**阶段目标**：读懂 DINO-WM 的数据、预测器和 CEM；使用官方 checkpoint 在 Push-T 完成至少一批成功/失败 episode。

### A. 先学习与阅读

- [ ] `[P0]` 精读 DINO-WM 的 Method、Planning、Experiments，并浏览 Appendix 配置。
- [ ] `[P0]` 画出冻结 DINOv2 Patch → 状态/动作融合 → 预测器 → latent rollout → goal cost → CEM 的计算图。
- [ ] `[P0]` 整理原文已验证的表征消融、未见配置结果、离线数据覆盖局限。
- [ ] `[P0]` 手工计算一个两次迭代的 toy CEM 例子，掌握候选/精英/更新分布。
- [ ] `[P1]` 阅读 PlaNet 中的潜在规划思路，作为前置背景。

### B. 具体复现

- [ ] `[P0]` 建立单独的 `envs/dino_wm` 环境；记录 git commit、依赖版本与驱动。
- [ ] `[P0]` 下载 Push-T 官方 checkpoint 与最小数据；检查目录和 hash。
- [ ] `[P0]` 运行作者给出的 Push-T `plan_pusht.yaml`，保存原始日志、视频和每个 episode 的成功标记。
- [ ] `[P0]` 从代码核对 observation/action/state/goal 的 shape、单位、时间尺度。
- [ ] `[P0]` 进行固定 10–20 个 episode 的 smoke eval，收集每 episode 成功率/耗时/失败日志。
- [ ] `[P1]` 在同模型上测试两个不同的规划参数，仅用于理解对时延的影响，不当成论文新结论。

### C. 拓展研究思考（本周不训练新方法）

- [ ] `[P1]` 记录：模型是预测 latent patch，还是原始像素？哪些变量可在模拟器中获取真实状态？
- [ ] `[P1]` 列出未来可能造成规划误差的因素：观测变化、动作外推、环境物理变化、CEM 优化失败。

### D. 交付与 Gate G1

- [ ] `notes/dino_wm.md`（3–5 页以内，包含已有论文结论）。
- [ ] `runs/w1_dino_official/`（配置、视频、评测 JSON、错误日志）。
- [ ] **Gate G1**：至少能稳定复现官方权重在 Push-T 上的规划**流程**，记录实际结果；不能要求某个未验证的成功率。

***

## Week 2 — LeWM：理解端到端 JEPA 训练并跑通官方基线

**阶段目标**：能讲清 LeWM 与 DINO-WM 的区别，跑通 LeWM 的权重加载、latent MPC 与 Push-T。

### A. 先学习与阅读

- [ ] `[P0]` 精读 LeWM Architecture、SIGReg、Planning、实验与局限。
- [ ] `[P0]` 理解 trainable encoder、next-embedding prediction、SIGReg，知道为何 decoder 不是主训练路径。
- [ ] `[P0]` 对照原文 LeWM 与 DINO-WM 的数据效率与规划速度实验；标注已做过的对比。
- [ ] `[P1]` 查 SIGReg / LeJEPA 的原理与数值稳定性；只需理解项目代码中实际用到的实现。

### B. 具体复现

- [ ] `[P0]` 安装 `stable-worldmodel[train,env]` 与 LeWM 官方代码；核实训练/评测依赖。
- [ ] `[P0]` 下载并转换 Push-T 官方权重（若来自 HF `weights.pt`，按 README 转换为期望的 `_object.ckpt`）。
- [ ] `[P0]` 跑 `python eval.py --config-name=pusht.yaml policy=pusht/lewm` 或适配实际 checkpoint path。
- [ ] `[P0]` 复现固定 smoke episode 的日志与视频；记录规划时间、预测长度、动作执行时长。
- [ ] `[P0]` 对比两个 repo 的数据字段和任务定义，形成 `data_contract.md`。
- [ ] `[P1]` 运行 1 个 forward/backward 训练 batch，检查 encoder/predictor 参数有梯度。

### C. 拓展研究思考

- [ ] `[P1]` 仅写成**假设**：低维状态对哪些运动信息可能不敏感？是否需要额外状态 Probe？
- [ ] `[P1]` 记录当前两个官方 checkpoint 的评测差异来源，不直接比较成功率高低。

### D. Gate G2

- [ ] `notes/lewm.md` + `notes/dino_vs_lewm_architecture.md`。
- [ ] `runs/w2_lewm_official/`，包含视频、耗时、运行配置。
- [ ] **Gate G2**：能在 Push-T 跑通两模型的官方规划流程；知道代码在哪一层计算 latent goal cost。

***

## Week 3 — JEPA-WMs 与训练准备：建立可复现的数据和配置

**阶段目标**：避免盲目训练。先对照已有设计研究，再检查训练数据、图像/动作时间同步及实际算力。

### A. 先学习与阅读

- [ ] `[P0]` 精读 JEPA-WMs 的设计选择和结论；输出“哪些消融不用再做”的列表。
- [ ] `[P0]` 理解 single-step vs multi-step rollout training、history length、AdaLN 与 planning cost 的关系。
- [ ] `[P1]` 读官方 README 中 Push-T 数据来源及离线训练/单卡评测入口。

### B. 具体复现/准备

- [ ] `[P0]` 检查 DINO-WM `pusht_noise` 和 LeWM `pusht_expert_train`：episodes 数量、分辨率、动作范围、帧采样、proprio 字段。
- [ ] `[P0]` 为各自的原始数据生成 `manifest.json`（episode_id、长度、来源、hash）。
- [ ] `[P0]` 为后续公共测试写 `eval_cases.json`，包含初始状态/目标/随机种子，能确定性重建。
- [ ] `[P0]` 各跑 **100–200 个训练 step**，记录 GPU 显存、step/s、CPU/RAM、IO、checkpoint 是否可重载。
- [ ] `[P0]` 在 DINO-WM 中确认冻结 encoder、decoder 可选；LeWM 中确认 encoder 有梯度，SIGReg 数值正常。
- [ ] `[P1]` 能加载 JEPA-WMs Push-T 官方权重并做至少 1 次有效规划；困难时仅保留官方参考配置与权重，后面再处理。
- [ ] `[P1]` 尝试共用数据转换，进行 `(observation, action, next_observation)` 逐帧一致性验证。

### C. 拓展研究思考

- [ ] `[P1]` 制作“严格公平可行性报告”：是否能统一动作、帧采样、图像输入、proprio、数据来源？
- [ ] `[P1]` 如果不可行，明确哪些结论仅能在各自官方协议下成立。

### D. Gate G3

- [ ] `configs/experiment_registry.yaml`、`data/manifests/`、`docs/data_contract.md`。
- [ ] `benchmarks/throughput.md`（显存和训练速度实测值）。
- [ ] **Gate G3**：训练 200 steps 无 NaN，checkpoint 恢复正常，后续 GPU 时间可按真实吞吐估算。

***

## Week 4 — 独立训练 DINO-WM 与 LeWM

**阶段目标**：真正训练出两个可以进行规划的世界模型，而不是只有作者权重。

### A. 先学习与阅读

- [ ] `[P0]` 理解训练损失和验证损失的区别；检查 latent target 是否从正确的时间索引构建。
- [ ] `[P0]` 了解动作条件模型的“捷径学习”：忽略动作也能降低短期损失的问题。
- [ ] `[P1]` 阅读官方论文附录对应的学习率、batch size、epoch、预测目标和 optimizer 细节。

### B. 具体复现

- [ ] `[P0]` **DINO-WM**：从头初始化 Dynamics 预测器；冻结官方 DINOv2；在 Push-T 训练到明确的验证效果/既定预算。
- [ ] `[P0]` **LeWM**：从头初始化 encoder/predictor；按官方 `L_pred + SIGReg` 训练；记录关键损失项与训练稳定性。
- [ ] `[P0]` 每个训练作业保存 best/last checkpoint、loss CSV、完整 merged config、seed、GPU 记录。
- [ ] `[P0]` 每个模型用固定 10–20 episodes 进行快速规划测试；确认不是仅 loss 下降。
- [ ] `[P0]` 与各自官方权重**同协议**比对规划成功率及耗时，讨论差距（数据、训练时长、预处理、优化器）。
- [ ] `[P1]` 核对官方 encoder 冻结与 decoder 配置，主复现遵从所选官方配置；无解码器分支仅在原配置允许或用户确认后另列实验，不因节省资源擅自替换。

### C. 拓展研究思考

- [ ] `[P1]` 检查被预测的状态是否对候选动作真正有响应：同起点下给不同动作，未来 latent 是否明显不同？
- [ ] `[P1]` 记录易失败的初始状态，供后续诊断，但**不能据此筛掉正式测试集中的难例**。

### D. Gate G4

- [x] 两个独立训练输出已保存。实际路径：DINO `runs/reproduction/dino/checkpoints/` 与训练状态 `training_best.pth/training_last.pth`；LeWM `runs/reproduction/lewm/checkpoints/completed_step10000/{best,last}.ckpt`（已从系统盘复制并校验）。权重保留服务器，不上传 GitHub。
- [x] `reports/reproduction_fidelity.md` 已补双模型 G4 状态，LeWM 细节见 `reports/lewm_w4_fidelity.md`；各模型内部同协议对比，不混跨论文成功率。
- [x] **Gate G4 工程门槛通过（2026-12-02）**：两自训模型均完成完整规划并有成功案例。LeWM 同一批20个来源窗口：官方19/20、自训best（9500步）5/20；DINO结果见W5记录。两者训练均为10000更新预算，不代表完整100epochs或独立测试泛化；LeWM reset后实际状态尚未逐项留存核验。
- 后续仍须保留失败案例、排查动作/帧对齐与优化误差；Gate通过不等于已证明跨模型公平或动力学准确。核心文档推送成功后再清理评测中间产物。

***

## Week 5 — 统一评测协议：从“能运行”到“可比较”

**阶段目标**：构建严谨的 Push-T 预测与规划评测套件。

### A. 先学习与阅读

- [ ] `[P0]` 理解 controlled experiment：为什么共享测试 episodes、目标、动作约束、规划预算是必要的？
- [ ] `[P0]` 理解“固定模型单独评测”和“在相同训练数据下比较模型”两类结论不能混用。
- [ ] `[P1]` 阅读 JEPA-WMs 官方 eval/online_plan_evals 与 state head 文档。

### B. 具体复现/评测

- [ ] `[P0]` 实现或封装 `ModelAdapter`：`encode_obs`, `predict_next`, `predict_rollout`, `load_checkpoint`。
- [ ] `[P0]` 实现 `PlannerAdapter`：输入 start/goal 与模型，输出动作序列并记录候选数/迭代数/模型调用数。
- [ ] `[P0]` 实现 `EpisodeRunner`：设置固定 seed、初始状态、goal、动作执行频率并保存轨迹。
- [ ] `[P0]` 保存 JSONL：每 episode 的 `success`, `coverage/score`, `steps`, `plan_time`, `model_calls`, `env_terminated`, `failure_reason`。
- [ ] `[P0]` 设置 **smoke 20 个**、**validation 50 个左右**、**formal 100–200 个或更多**配对测试 cases；正式样本量按 GPU 成本与置信区间宽度调整。
- [ ] `[P0]` 明确算法内部的 replan frequency：如果不同仓库不能直接统一，分开标识官方协议与自定义协议。
- [ ] `[P1]` 引入 JEPA-WM 官方 checkpoint 作为第三条参考行，同时标注 `official-pretrained / different-training-data`。
- [ ] `[P1]` 生成固定计算预算下的 planner 曲线（success vs seconds 或 model calls）。

### C. 拓展研究思考

- [ ] `[P1]` 记录“模型 A 在官方协议更快”是否仅因 token 数、候选数量或 GPU 差异，而非预测机制本身。
- [ ] `[P1]` 用同一模型比较 baseline CEM vs 更强 CEM，确认规划器优化失败的规模。

### D. Gate G5

- [ ] `src/eval/`, `src/adapters/`, `configs/eval/`, `reports/table_id.csv`。
- [ ] **Gate G5**：给定 checkpoint + manifest + seed，能重复生成相同的环境/目标与可追踪的结果。

***

## Week 6 — 动力学分析：预测误差如何关联规划结果？

**阶段目标**：建立配对多步预测、物理状态与闭环结果的证据链；区分预测误差、Probe 误差与规划搜索问题。

### 执行校准（2026-12-03，基于 W5 已完成结果）

W5 三后端工程及核心评测已完成，见 `docs/w5_status.md`。本周先做 DINO-WM 两权重主线；LeWM 已不再以服务器维修为前置阻塞，列为第二阶段；JEPA-WM 保留官方参考，不默认增加完整第三套动力学实验。本轮DINO/LeWM评测和局部G6定位已完成，详见 reports/week6/README.md；长期历史长度改动仍保留为后续研究。

**现在明确**

- [x] 冻结 DINO-WM 官方与自训 10,000-update 两版本，保存 checkpoint hash、训练配置和实际所选 best/last 标识。自训 batch 8、冻结 DINOv2、无 decoder、图像+proprio 输入不变。后续完整100 epochs权重作为新版本，不覆盖旧结果。
- [x] 复用 W5 adapters、case/seed追踪和状态动作记录，新建 `runs/week6_rollout/`；不改写 W5 结果，不启动新的世界模型训练。
- [x] 先审计数据契约：history、动作归一化与展开、proprio反馈、state字段、时间戳及帧动作对齐。核实1/5/10/20模型步是否对应5/25/50/100基础控制步；分别登记控制dt、物理子步与视频fps，核实前不当作测量事实。
- [x] W5 DINO状态/动作NPZ已保留，但没有逐步图像与预测latent；先检查各版本字段及可重放性。由原始数据或同环境动作重放恢复观测，验证状态轨迹一致后再编码；不能直接从物理state假造模型观测。历史v1如需恢复环境动作，使用该次配置及归一化参数。
- [x] 区分两类样本：离线真实动作窗口用于多步预测主评测；W5实际执行动作轨迹用于闭环诊断。W5 DINO预算75控制步，不能据此声称已获得100控制步的20模型步闭环真值；20步优先用足够长的原始离线轨迹。额外延长执行必须另建协议和案例。
- [x] 按完整来源episode定义train/dev/eval用途并保存manifest及重叠审计。W5 DINO各阶段仅7条来源轨迹；已查看过的W5 formal可用于已知案例诊断，不再称全新封存测试。LeWM训练为clip-level划分，其既有结果不能冒称episode隔离泛化。
- [x] 同一批满足完整history及20步未来的窗口用于各horizon主对照，官方/自训使用完全相同输入及真实动作；记录每层长度筛选和排除数量。短序列补充结果单列，不能混入主曲线。
- [x] free rollout只在起点输入真实历史，随后反馈自身预测；不能逐步注入真实未来图像或proprio。审计原生predictor是否预测proprio及其反馈方式，不擅改机制。teacher-forced one-step沿真实序列单列，不把它称为5/10/20-step free rollout。
- [x] latent按视觉patch与proprio等实际分量分别记录；归一化统计仅用train拟合、dev确定稳定化规则并冻结。即使共享冻结DINOv2也须核实特征层、预处理、归一化和尺度一致；完整融合latent原始MSE不直接排名。
- [x] 真实物体状态仅作评估/Probe标签。推杆位置、物体位置分别报告环境坐标单位，朝向采用周期误差；速度仅在字段或dt可验证时报告并说明差分定义。未知长度标定不换算为米。
- [x] 同协议轻量Probe只用train拟合、dev选参数，episode分组并冻结eval；先报告真实编码上的误差，再报告预测编码上的误差。若两模型视觉编码完全相同，优先复用同一视觉Probe；融合特征Probe另列。无可信Probe时只报告latent与真实执行轨迹，不能声称已测得预测物理误差。

**根据实验结果再调整**

- [x] 先做小批工程smoke，再冻结正式窗口数量；依据可用独立来源、20步长度覆盖和GPU成本决定规模，不沿用W5的20/50/100数字冒充独立样本量。
- [x] LeWM第二阶段按相同指标定义补齐，但使用其原生时间尺度和数据契约。记录自训实际所选checkpoint（W5为best 9500步、训练总预算10000步），不写成10000步权重。跨仓库不强行统一latent或直接合并排名。
- [x] 依据误差趋势、Probe可靠性与配对执行证据，决定重点分析接触、位置、朝向、目标表示或搜索；证据不足保留“不确定”。
- [x] 若需更换Probe、增加长执行或其他对照，先记录原因、开发集选择与版本，不用eval选择参数，不删原有机制和必要对照。

### A. 先学习与阅读

- [x] `[P0]` 结合实际代码说明teacher-forced与free rollout的输入、预测目标、首个反馈步骤及proprio反馈。
- [x] `[P0]` 区分latent误差、Probe测量误差、物理状态误差与闭环任务成功。
- [x] `[P1]` 阅读LeWM probing、JEPA-WMs state head实现说明；不默认下载安装新state decoder。

### B. 具体评测

- [x] `[P0]` 完成字段、时间尺度、重放一致性及episode重叠审计，生成固定rollout manifest与完整merged config。
- [x] `[P0]` 两个DINO版本对同一起点和固定真实动作计算1/5/10/20步free rollout；teacher-forced与短序列补充结果分别保存。
- [x] `[P0]` 输出分量latent误差及train统计标准化误差，按来源episode汇总并给分组区间；重叠窗口不当独立轨迹。
- [x] `[P0]` 导出真实物理状态和可验证单位；与模型预测物理轨迹的比较须经通过误差审计的Probe。
- [x] `[P1]` 训练轻量state probe，报告真实/预测编码上的位置与周期角度误差、必要时速度误差，以及分布外适用边界。
- [x] `[P0]` 从W5同协议配对结果确定成功/失败、两权重结果不一致及CEM预算变化案例；冻结选择规则，不只展示有利案例。重放原执行动作，分析分歧首次出现、真实/预测轨迹、最终偏差和接触证据。
- [x] `[P0]` 接触优先取模拟器实际接触记录；仅有距离时标为接近代理，不能等同真实接触。重放不一致的案例单列，不能用于精确动力学归因。
- [x] `[P1]` 关联分析使用同一episode实际执行动作上的误差与其规划结果；阈值仅用dev确定，优先连续误差分析，来源分组统计，不把相关当因果。

### C. 拓展研究问题

- [x] `[P1]` 复用W5同模型10/30/60轮CEM对照，而非重新运行整套预算。当前预算增大未显示一致收益，既不证明搜索充分，也不证明失败都来自模型。
- [x] `[P1]` 最小定位对照：固定真实动作比较预测与真值；固定模型比较已有CEM预算；对最终目标比较实际latent goal cost与物理误差。仅必要时新增单因素实验，区分目标表征、动作预测与搜索证据。
- [x] `[P2]` 历史长度变化涉及训练与输入契约，保留为后续研究；不直接改当前checkpoint的历史长度冒充受控消融。

### D. 交付与 Gate G6

- [x] `data/manifests/w6_rollout_*.json`：来源分组、窗口、排除统计和split用途。
- [x] `configs/rollout/`、`reports/w6_data_audit.md`：版本hash、时间尺度、输入反馈、重放及隔离限制。
- [x] `reports/rollout_horizon.csv`：模型、checkpoint、数据/协议、horizon及控制步、rollout类型、分量指标、有效窗口/来源数和区间；`reports/probe_metrics.csv`单列Probe自身误差。
- [x] `figures/rollout_error_vs_horizon.png`、`figures/failure_case_*.png`及对应数值记录；`reports/w6_failure_analysis.md`记录证据、替代解释和“不确定”项。
- [x] **DINO Gate G6**：完成配对多步预测与数据审计，至少一组执行案例形成可核查的预测/规划定位证据；不能定位时明确标为诊断未闭合，不能仅凭出图宣称已定位。
- [x] **跨模型 G6**：LeWM补齐对应证据后单独验收。DINO通过不等于跨模型通过，JEPA参考行不自动构成动力学分析完成。

***

执行记录（2026-12-03）：两模型×两权重×30长窗口（10来源），1/5/10/20步free和teacher-forced均完成；64/16组Probe及DINO共享视觉Probe完成；80条W5闭环重放匹配。可达参考动作与原动作的原生代价排序对照已定位DINO自训、LeWM官方的局部前向排序错误，以及DINO官方的已知候选搜索差距。G6局部诊断通过；不宣称唯一失败根因或严格跨模型排名。视频30fps与控制10Hz分开登记。核心报告、数值和18组图已整理。

## Week 7 — OOD 与离线数据覆盖：找到可研究的失效机制

**阶段目标**：将泛化从口号变为可复现的 split 与干预实验。

### 执行校准（2026-12-02）

**现在明确**

- [ ] 先做 DINO-WM 初始条件偏移，ID/OOD 保持同任务、合法初始状态及可达目标；外观、动作执行扰动和动力学变化分开命名、配置及报告。
- [ ] 覆盖参考分布只能从训练数据建立，生成规则、阈值和扰动强度在 train/dev 确定，冻结后生成封存测试。固定离线数据未明确留出区域时，不宣称具有严格未见区域 OOD。
- [ ] 30%/100% 数据覆盖实验仍为本周 P0，按完整 episode 分组，保存抽样 seed、清单及哈希。登记为新训练作业，不将当前单个 checkpoint 当作覆盖对照。
- [ ] 保留对应 ID 对照、官方成功判据、连续位置/角度误差、规划成本和失败类型；来源轨迹相关性须进入统计设计。

**根据实验结果再调整**

- [ ] 用 W6 和开发集证据选择最有支持的失效维度，再冻结正式 OOD 条件；不能根据正式结果增强扰动或事后重定义 OOD。
- [ ] 数据覆盖训练开跑前确定主比较是等更新预算还是等 epochs，并记录样本呈现量、吞吐和实际成本；不要同时更换模型机制。预算需按实测成本落实，未运行则明确标待完成。
- [ ] 若没有稳健下降，检查偏移有效性、难度混淆和独立样本数，允许报告未发现失效；不为了进入 W8 制造下降。先记录 DINO 证据，LeWM 的共同/不同失效结论待补。

### A. 先学习与阅读

- [ ] `[P0]` 区分训练集内数据偏移（ID）、OOD 初始状态、外观扰动、动作/动力学偏移。
- [ ] `[P1]` 阅读 DINO-WM 的未见环境配置实验、LeWM 的物理异常/数据覆盖局限。
- [ ] `[P1]` 学习离线控制中 train/test support mismatch 的基本原理。

### B. 具体评测

- [ ] `[P0]` **主 OOD：未见初始状态区域**。在可控制的模拟器初始化 API 上，预先定义训练覆盖/测试留出区域，确保不重叠；如仅复用固定离线数据，应清楚说明“测试 OOD”具体如何定义。
- [ ] `[P0]` 保留与 OOD 对应的 ID 测试集，比较成功率、planning time、rollout physical error。
- [ ] `[P0]` **数据覆盖实验**：对至少一个模型按完整 episode 抽取 30% / 100% 训练数据，保持优化预算记录清楚，避免按帧随机切分造成泄漏。
- [ ] `[P1]` **外观扰动**：增加受控背景/颜色或传感器噪声；确保同样影响当前/目标图像且不改变真实目标语义。
- [ ] `[P1]` **动作扰动**：在模拟器执行端添加小幅有界动作噪声，明确是否属于新动力学/扰动测试，而非纯视觉 OOD。
- [ ] `[P0]` 将所有扰动强度在开发集确定，正式测试不可根据模型表现来反复调参。
- [ ] `[P0]` 生成各 OOD 条件下的配对效果及失败类型占比，区分模型不可靠与规划器收敛失败。

### C. 拓展研究问题（本周需要挑选一个）

- [ ] `[P0]` 选择**最有实证支持**的一类失败：训练动作覆盖不足 / OOD 初始状态 / 外观偏移 / 执行扰动。
- [ ] `[P0]` 写研究假设卡：`失败现象 → 证据 → 可能机制 → 反证实验 → 候选干预`。
- [ ] `[P1]` 如果两个模型都没有明显下降，重新检查偏移有效性与测试样本量，不能通过随意加大扰动“制造失败”。

### D. Gate G7

- [ ] `splits/ood_manifest_v1.json`、`reports/ood_table.csv`、`figures/ood_heatmap.png`。
- [ ] **Gate G7**：选定一种可复现且有足够样本支持的失效模式，并明确它是否由不同模型共同出现。

***

## Week 8 — 风险估计诊断：先确认风险信号能否识别失败

**阶段目标**：不直接加入风险惩罚，先验证风险分数是否有实际预测价值。

### 执行校准（2026-12-02）

**现在明确**

- [ ] 使用 W6 的误差测量和 W7 的失效假设，在独立于拟合数据的开发分组验证风险；正式封存 test 不参与选分数、阈值或超参数。
- [ ] 预先登记固定动作、候选生成规则、模型版本、seed、误差标签和统计单位，按完整来源 episode 隔离拟合/验证；同轨迹候选不是独立样本。
- [ ] 单个确定性 checkpoint 不能直接提供 ensemble 分歧；选择 ensemble 时须明确成员训练、初始化 seed、数据和额外计算。支持度参考库仅来自 train。
- [ ] 同时记录识别效果、目标距离/轨迹长度等混淆、额外调用及耗时；先验证分数，不提前把风险项加入主规划实验。

**根据实验结果再调整**

- [ ] 根据 W7 的失效证据和可实现性选择先验证 disagreement 或 support score，必要时有记录地替换无效指标。
- [ ] 依据独立开发分组的稳健证据决定进入 Risk-aware CEM、支持度约束，或形成负面结果；不预设必须得到有效风险信号。
- [ ] 若需要训练额外预测器或扩大验证样本，先估算成本并补实验登记，不隐式简化 ensemble 机制来宣称复现。

### A. 先学习与阅读

- [ ] `[P0]` 阅读 PETS 的 ensemble 与 epistemic/aleatoric uncertainty 基础概念。
- [ ] `[P0]` 阅读 MOPO 中关于模型外推与惩罚的论证，并标注它与本项目的不同任务设定。
- [ ] `[P1]` 查阅近期 goal-conditioned visual world model 的不确定性/保守规划论文，补一页 related-work 查新；避免宣称简单 risk penalty 是创新。

### B. 研究试验（优先先做一个轻量指标）

- [ ] `[P0]` 在固定 validation episode 上采样候选动作序列，保留模型预测的终态和模拟器真实执行后的终态；遵守固定动作，不在线用真值修改模型。
- [ ] `[P1]` **候选 A：Ensemble disagreement**。对同一结构、不同 seed/小型预测器计算候选动作轨迹预测分歧。
- [ ] `[P1]` **候选 B：Data-support score**。测量候选动作及当前状态是否远离训练分布（例如 kNN 距离）；需单独验证 score 是否有效。
- [ ] `[P0]` 用独立 validation 数据计算 Spearman 相关 / AUROC / 分层误差（分数高是否对应更大真实误差或更高失败概率）。
- [ ] `[P0]` 记录不确定性估计的模型调用数和额外 GPU 时间；无效风险信号直接淘汰。
- [ ] `[P1]` 检查风险信号是否只是与轨迹长度、目标难度或目标距离相关，做控制变量分析。

### C. 决策规则（核心）

- **如果**风险分数能稳健识别高误差轨迹：W9 进入 Risk-aware CEM。
- **如果**仅能识别训练分布外动作，但对真实误差/失败作用较弱：优先试 Data-support-constrained CEM。
- **如果**风险分数几乎无识别能力：不要强行加惩罚；改做一个可解释的负面结果（例如何种 latent/分歧指标失效），并提出新的方法需求。

### D. Gate G8

- [ ] `reports/risk_validation.csv`、`figures/risk_vs_error.png`、`notes/risk_decision.md`。
- [ ] **Gate G8**：明确 **采用/不采用** 某风险指标及依据；严禁用最终测试集选择 `λ` 或风险算法。

***

## Week 9 — 基于证据的改进方法（二选一；必要时保留负面结果）

**阶段目标**：最多开发**一个主要改进模块**，避免过度堆叠。

### 执行校准（2026-12-02）

**现在明确**

- [ ] 固定世界模型 checkpoint、ID/OOD 案例、动作约束、目标和环境，先只改变规划器；模型训练改进作为另一实验版本。
- [ ] 固定 baseline，包括原始 CEM 和 W5 的更强 CEM 诊断配置，区分新增方法收益与简单增加搜索预算的收益。
- [ ] 使用配对 planner seeds；超参数仅由 train/dev 选择。风险项的额外计算、拒绝采样和候选重采样均纳入成本，等候选预算与等时延/调用预算分别声明。
- [ ] 延续官方机制时保留模拟器辅助早停标记；若另设不使用中间真实成功判断的部署协议，两侧同时采用并单列结果，不与旧协议混合。
- [ ] 保留 lambda=0/无约束、主要反证实验、ID 和主 OOD 结果；失败与过度保守结果同样归档。

**根据实验结果再调整**

- [ ] W8 Gate 后再选一个主要模块，并在运行正式 test 前冻结公式、权重/阈值、预算和消融；不提前承诺某一种方法有效。
- [ ] 若没有可靠信号，保留负面机制分析及问题重定义；不通过删除失败条件或使用 test 调参取得表面提升。
- [ ] 根据额外计算开销确定等成本对照的具体预算点；新增实验须登记修改动机，已经查看的测试集只用于明确标注的探索性分析。

### 候选 A：Risk-aware CEM

对候选动作序列 `A` 定义：

$$
J(A)=d(\hat z_{t+H}(A),z_g)+\lambda\sum_{k=1}^H w_k U_k(A).
$$

- [ ] `[P1]` 固定已经训好的世界模型与基础 CEM，仅修改候选动作评分。
- [ ] `[P1]` 仅在 validation set 选择 `λ`；包括 `λ=0` 基线和多个合理正值。
- [ ] `[P1]` 记录可能的过度保守：风险低但无法到达目标的动作可能被错误偏好。
- [ ] `[P1]` 与普通 CEM 比较相同候选/迭代次数、相同 wall-clock 或 model-call 预算。

### 候选 B：Data-support-constrained CEM

- [ ] `[P1]` 不确定性指标不可靠、但数据覆盖效应明显时，按动作支持度拒绝/惩罚明显远离训练分布的候选动作。
- [ ] `[P1]` 检查是否限制了所有有效探索路径，导致成功率下降。
- [ ] `[P1]` 同样使用 validation set 确定阈值，在 test set 仅一次冻结评估。

### 必做消融与负结果报告

- [ ] `[P0]` Baseline CEM vs 改进 CEM：同一世界模型、同一评测 episodes、同一环境扰动。
- [ ] `[P0]` ID 与主 OOD 条件均报告成功率、任务得分、规划时间、模型调用数、风险指标效用。
- [ ] `[P1]` 如果存在明显额外计算开销，再做等时延/等模型调用预算对比。
- [ ] `[P1]` 对最佳候选做至少一个反证：去掉风险项、打乱风险分数、或更换候选分布。
- [ ] `[P0]` 如改进失败，记录错误机制与调整方向，不允许删除失败实验或夸大提升。

### Gate G9

- [ ] `src/planner/risk_or_support_planner.py`、`reports/improvement.csv`、`reports/ablation.md`。
- [ ] **Gate G9**：得出可审计结论：有效/无效/条件性有效，以及成本代价。

***

## Week 10 — 可信验证、整理复现与简历交付

**阶段目标**：项目从一次实验变成可复用、可解释、能在面试中回答质疑的完整成果。

### 执行校准（2026-12-02）

**现在明确**

- [ ] 已完成 W5 三轮 MPC 的 smoke/validation/formal，分别为 20/50/100 对窗口；官方成功数 15/45/87，自训 14/42/76。它们是自定义协议基线，不等于完整官方协议或跨模型统一结果。
- [ ] formal_v1 已查看结果并分析具体案例。针对这些结果开发的方法，其再测须标探索性；新方法最终确认在参数冻结后使用预先封存测试，优先增加独立来源轨迹。同来源新窗口仍须声明依赖。
- [ ] 逐窗口指标与逐来源轨迹结果并报，置信区间按来源轨迹分组考虑；当前每组仅 7 条来源轨迹，重复 planner seeds 不能替代独立环境样本，也不能当训练 seed。
- [ ] 区分官方预训练与自训、10000 updates 与后续完整训练、官方与自定义协议、模型输入和 decoder 差异；含环境评估/视频的历史耗时不改名为纯推理耗时。
- [ ] 最终保留原定两个自训模型和实验表交付要求；LeWM 未补齐时标阶段性交付，不把 DINO-only 结果宣称为整个 G10 完成。GitHub 保留核心代码/配置/清单/指标/note，大视频和中间日志留服务器。

**根据实验结果再调整**

- [ ] 最终主结论和代表案例由 W6–W9 的真实证据决定，允许有效、无效或条件性有效；不提前填写提升幅度。
- [ ] 根据独立样本数、区间宽度和实测成本决定追加案例、评测 seed、训练 seed 或跨环境验证；区分新增确认实验与探索性补充。
- [ ] 完整 100 epochs、新模型或跨环境结果单独登记与验证，是否纳入最终主表按实际完成度决定；未完成项和结论边界保留在报告中。

**计划变更记录**：各阶段 Gate 后记录“证据 → 调整理由 → 涉及实验/配置/数据版本 → 旧结果适用范围”。不覆盖旧运行，不因负结果擅自删除原有机制、必要对照或修改成功标准。W5 冻结评测契约与防泄漏规则，W6–W9 的待决方法在各自开发阶段确定并于正式测试前版本化冻结。

### A. 方法与统计

- [ ] `[P0]` 锁定最终代码/模型/配置/数据 split；冻结测试集和参数，停止借助 test set 调参。
- [ ] `[P0]` 对 baseline 与改进执行**相同 episode 配对**，报告成功率、配对增减、95% CI（例如 bootstrap by episode）。
- [ ] `[P0]` 至少复测 3 个评测 seed 或多个配对 episode 集；不把单次评测偶然性当作结论。
- [ ] `[P1]` 对最关键的训练对照做 3 个训练 seed；算力不足时明确限制并保留单次训练结果。
- [ ] `[P0]` 自训 Checkpoint 与官方权重分表报告；只在有控制条件的实验中比较结构效应。

### B. 图表/案例

- [ ] `[P0]` 图 1：系统结构与模型比较流程图。
- [ ] `[P0]` 图 2：模型的 rollout 误差随 horizon 变化（原始数据，不合成）。
- [ ] `[P0]` 表 1：官方权重与自训的忠实复现结果。
- [ ] `[P0]` 表 2：统一 ID/OOD 对照结果。
- [ ] `[P0]` 表 3：主失效机制/数据覆盖实验。
- [ ] `[P1]` 表 4：改进模块、消融与时延代价。
- [ ] `[P0]` 至少 2 个**真实**案例：预测准确/规划成功、预测失败/规划失败；改进成功案例只在真实存在时展示。
- [ ] `[P0]` 给出 GIF/MP4 演示、失败原因说明及对应 episode ID。

### C. 工程交付

- [ ] `[P0]` 完成 GitHub README：项目问题、原论文致谢、环境、数据获取、训练命令、评测命令、结果、限制。
- [ ] `[P0]` 完成 `reproduce.sh` 或 Makefile 入口，分别可运行模型加载、单 episode 推理、固定基准评测。
- [ ] `[P0]` 完成 `docs/experiment_protocol.md` 和 `docs/failure_analysis.md`。
- [ ] `[P0]` 对外公开前检查原始数据和权重的**许可/授权范围**；不能随意重新打包受限制的数据。
- [ ] `[P1]` 录制 3–5 分钟项目技术介绍，练习解释结论与限制。

### D. Gate G10

- [ ] **Gate G10**：拿到项目仓库、两个自行训练模型、完整实验表、至少一个研究结论（可以是负结果），能够在 5 分钟内讲清“任务→模型→评测→发现→改进/限制”。

***

# 七、正式实验协议设计（必须在 W5 冻结）

## 7.1 实验矩阵与优先级

| 实验 ID | 问题 | 模型 | 评测设置 | 优先级 |
| --- | --- | --- | --- | --- |
| E0 | 官方模型是否可规划？ | DINO/LeWM（各自官方权重） | 各自官方 Push-T | `[P0]` |
| E1 | 自训是否达到有效规划？ | DINO/LeWM 自训 | 各自同协议与官方权重比较 | `[P0]` |
| E2 | 统一条件下 ID 规划表现如何？ | 两自训模型 | 同测试 episode、目标和动作约束 | `[P0]` |
| E3 | OOD 初始条件下表现如何？ | 两自训模型 | 固定 OOD split | `[P0]` |
| E4 | 1/5/10/20-step 误差如何变化？ | 两自训模型 | 固定真实动作序列，free rollout | `[P0]` |
| E5 | 离线数据覆盖对成功率有何影响？ | 至少一模型 | Episode-level 30% / 100% 训练集 | `[P1]` |
| E6 | 风险分数能否预测真实错误？ | 首选一模型 | 验证集 risk–error 诊断 | `[P1]` |
| E7 | 风险/支持度规划是否有效？ | 固定一个 world model | 原始 CEM vs 改进，配对 episode | `[P1]` |
| E8 | 更先进模型怎样表现？ | JEPA-WM 官方权重 | 统一任务级参考，训练不可控 | `[P1]` |
| E9 | 机制是否跨环境成立？ | 选定模型 | PointMaze 或 Two-Room | `[P2]` |

## 7.2 必须避免的常见混淆

1. **模型 vs 规划器**：先固定世界模型只换规划器，再固定规划器比较世界模型；不允许一次修改多项后归因于单一模块。
2. **成功率 vs 预测误差**：训练损失不是规划指标；自有 latent 的数值尺度不一定可比。
3. **模拟器观测 vs 学习输入**：模拟器可输出物体真实坐标供评测，但 image-only 主实验不能把这些坐标偷偷输入模型/规划器。
4. **随机种子**：区分 `model_train_seed`、`episode_generation_seed`、`planner_sample_seed`；规划随机性在模型对照中尽量配对。
5. **标签泄漏**：Probe 训练、OOD 阈值和 λ 选择只能使用 train/dev；test 最后评估。
6. **数据分组**：按完整 episode / 场景分组，不能相邻视频帧同时进入训练和测试。
7. **视觉目标合法性**：目标图像应来自同任务定义的可达状态，记录目标采样逻辑，不随模型优劣变化。
8. **任务难度**：使用相同 starts/goals，比不同数据来源下各自 random goal 更可信。
9. **时间尺度**：不同源码 `frameskip`、动作 repeat、planning horizon 必须映射到模拟器物理步数。
10. **近似公平**：若相同 FLOPs 难以准确估计，至少做 `success vs wall-clock planning latency / model calls` 曲线。

## 7.3 推荐输出指标

**主指标（必做）**：成功率（按任务官方定义）、任务连续得分/覆盖率（如环境提供）、每 episode 规划时间、平均/尾部规划时延、模型调用次数、OOD 成功率差（ID–OOD）。

**辅助指标**：各模型内部的 latent error、统一物理状态预测误差（依赖 probe 或模拟器状态）、模型分歧分数–真实误差的相关性、action support score 分层后的成功率。若失败 episode 数少，报告置信区间并谨慎解释。

***

# 八、拓展研究：如何判断问题值得做？

## 8.1 优先研究问题 RQ1（P0）

**RQ1：离线状态–动作覆盖与未见起始条件，会如何影响视觉潜在世界模型的规划可靠性？**

- **已有依据**：DINO-WM 与 LeWM 讨论离线数据覆盖/泛化限制；但对指定 OOD 协议下的对照结果不能预先假定。
- **可证伪预测**：某些 OOD 条件下误差和失败率应相对 ID 明显增加；如果没有，说明这个基准/偏移不构成有效挑战。
- **核心实验**：固定模型与 CEM，比较 ID/OOD；可选 30/100% episode 训练覆盖。
- **主要产出**：回答模型在什么具体条件下失败，而不是给泛泛的“泛化不好”结论。

## 8.2 研究问题 RQ2（P1）

**RQ2：模型预测误差、ensemble disagreement 或离线动作支持度，能否识别高风险规划候选轨迹？**

- **已有依据**：PETS/MOPO 的不确定性与离线模型外推研究；但在这两种视觉 JEPA 模型与 Push-T 目标条件 CEM 中，仍需针对实验协议检验。
- **可证伪预测**：风险分数若不能预测物理轨迹误差或规划失败，就不应作为 CEM 惩罚项。
- **核心实验**：训练/开发轨迹上拟合或统计风险，独立验证集上评估排序与 calibration；分层检查难度混淆。

## 8.3 研究问题 RQ3（P1）

**RQ3：在预测风险可测的前提下，是否能通过保守候选筛选改善 OOD 规划，且不过度损害 ID 任务？**

- **已有依据**：一般意义上的保守/风险感知规划已有先例，不是“全新方法”。
- **实验设计**：固定 world model，比较普通 CEM / 风险惩罚 / 数据支持约束。仅调一个超参族，报告成功率–时延权衡。
- **判定标准**：只在预先选定的 OOD 条件和未见测试集上判断；ID 大幅退化也必须报告。

## 8.4 项目路线分岔（重要）

```
W7: 是否存在可重复的 OOD 失效现象？
  ├── 否 → 检查测试功效/协议，整理稳健性边界，暂不做规划改进
  └── 是 → W8: 是否存在可验证的风险预测信号？
       ├── 否 → 研究风险指标为什么失效，选择新的假设/表示，不强行惩罚
       └── 是 → W9: 尝试风险/支持度约束规划
              ├── 改善 → 做 ablation、成本对照、跨种子验证
              └── 无改善 → 定位过度保守/规划预算混淆，报告负面结果
```

***

# 九、最终交付文件与仓库结构

```
visual-latent-wm-robust-planning/
├── README.md
├── docs/
│   ├── project_spec.md                  # 研究问题与项目边界
│   ├── experiment_protocol.md          # 评测协议与公平性限制
│   ├── data_contract.md                # 数据字段/时间对齐
│   ├── reproduction_fidelity.md        # 官方与自训复现差异
│   └── failure_analysis.md
├── notes/
│   ├── dino_wm.md
│   ├── lewm.md
│   ├── jepa_wms.md
│   └── prior_uncertainty_planning.md
├── configs/
│   ├── train/
│   ├── eval/
│   └── sweeps/
├── splits/
│   ├── pusht_train_val_test.json
│   └── ood_manifest_v1.json
├── src/
│   ├── adapters/                # DINO, LeWM, JEPA
│   ├── eval/                    # EpisodeRunner, metrics
│   ├── diagnostics/             # rollout, probe, support, risk
│   ├── planner/                 # baseline CEM, optional extension
│   └── common/
├── tests/                       # action alignment / deterministic reset / checkpoint reload
├── scripts/                     # reproduce, eval, plot
├── reports/
│   ├── reproduction_fidelity.csv
│   ├── id_ood.csv
│   ├── rollout_error.csv
│   └── risk_ablation.csv
├── figures/
├── videos/
└── references.md
```

**仓库策略**：三个论文原始仓库可作为 git submodule / 外部依赖，不建议直接复制后删掉作者信息。自有代码集中在 `src/adapters/` 和评测/拓展模块；标注哪些内容来自原论文、哪些为自己的新实现。

## 9.1 最终结果的建议表格

**Table 1：原始协议复现（不能跨论文比较优劣）**

| Model | Checkpoint | Protocol | Task Success | Planning Time | Notes |
| --- | --- | --- | --- | --- | --- |
| DINO-WM | Official | DINO official | 待测 | 待测 | 论文参考 |
| DINO-WM | Self-trained | DINO official | 待测 | 待测 | 独立训练 |
| LeWM | Official | LeWM official | 待测 | 待测 | 论文参考 |
| LeWM | Self-trained | LeWM official | 待测 | 待测 | 独立训练 |

**Table 2：统一测试协议（明确训练差异）**

| Model | Training Data | Extra Proprio? | ID Success | OOD Success | Planning Latency |
| --- | --- | --- | --- | --- | --- |
| DINO-WM | 统一/原始，注明 | No (main) | 待测 | 待测 | 待测 |
| LeWM | 统一/原始，注明 | No | 待测 | 待测 | 待测 |
| JEPA-WM | Official-pretrained | 按权重配置 | 待测 | 待测 | 待测 |

**Table 3：机制/方法扩展**

| Model + Planner | Risk Method | ID Success | OOD Success | Time | Calls |
| --- | --- | --- | --- | --- | --- |
| Fixed WM + CEM | None | 待测 | 待测 | 待测 | 待测 |
| Fixed WM + Candidate Extension | Ensemble/Support | 待测 | 待测 | 待测 | 待测 |

***

# 十、风险预案、取舍与时间压缩

| 风险 | 典型表现 | 优先处置 | 不应做的事 |
| --- | --- | --- | --- |
| DINO-WM 旧依赖冲突 | MuJoCo、Python 环境安装失败 | 单独 Conda/Docker，先跑 Push-T | 为省事全部升级导致不可复现 |
| LeWM 权重格式不一致 | 找不到 `_object.ckpt` 或反序列化失败 | 按 README 权重转换和 policy 命名 | 随意重命名 `weights.pt` |
| 数据集不一致 | 两模型动作尺度/轨迹类型不同 | 数据适配和对齐验证；比较结论降级 | 宣称相同数据公平训练 |
| 服务器资源不足 | OOM / RAM 或磁盘压力 | 实测定位，优先顺序执行与缓存管理；设定变更先确认，必要时调整服务器资源 | 擅自降低 batch/horizon/分辨率或删机制并称等价复现 |
| 自训练难以规划 | loss 降了但策略不工作 | action temporal alignment + CEM + goal cost 排查 | 直接进入 OOD/新算法 |
| 不同 latent 指标不可比 | MSE 数值差异极大 | 共同物理状态 head/标准化/单模型比较 | 直接排名原始 latent MSE |
| 风险指标不相关 | Ensemble variance 与错误无相关 | 做负面分析，重定义风险 | 先调 λ 到测试集“有效” |
| 改进损害 ID | 过度保守 | 报告 ID/OOD 权衡与时延 | 只选 OOD 最好的几例 |

<!--editor-kit-table-meta=%7B%22version%22%3A1%2C%22cells%22%3A%5B%7B%22row%22%3A2%2C%22col%22%3A1%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E6%89%BE%E4%B8%8D%E5%88%B0%20%22%7D%2C%7B%22insert%22%3A%22_object.ckpt%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%20%E6%88%96%E5%8F%8D%E5%BA%8F%E5%88%97%E5%8C%96%E5%A4%B1%E8%B4%A5%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A2%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E9%9A%8F%E6%84%8F%E9%87%8D%E5%91%BD%E5%90%8D%20%22%7D%2C%7B%22insert%22%3A%22weights.pt%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%5Cn%22%7D%5D%7D%5D%7D-->

## 10.1 如果只有 6 周：压缩为“可靠的简历版”

- **第 1 周**：集中读 DINO-WM/LeWM，跑通两官方权重。
- **第 2 周**：独立训练两模型，至少完成 Push-T checkpoint 和规划。
- **第 3 周**：固定协议实现统一 ID 评测及多步误差分析。
- **第 4 周**：构造一种 OOD 条件和一项数据覆盖实验，找出失效机制。
- **第 5 周**：仅当风险信号有效时尝试一个改进；否则完成严格诊断报告。
- **第 6 周**：配对评估、案例、图表、GitHub、简历素材。

**压缩时优先删掉**：JEPA-WM 实际跑通、第二环境、多个 OOD 类型、自适应 Horizon、全模型多训练种子；**不能删掉**：两个独立训练、真实规划评测、固定测试协议、失败分析和正确归因。

***

# 十一、面试自检与简历叙述边界

## 11.1 面试中应能回答的技术问题

- [ ] `[P0]` DINO-WM 为何不生成像素？冻结 DINOv2 有何优势和潜在局限？
- [ ] `[P0]` LeWM 的 SIGReg 如何帮助训练稳定？和 stop-gradient/EMA 有什么关系？
- [ ] `[P0]` 什么是 action-conditioned dynamics？如何排除模型忽略动作？
- [ ] `[P0]` 你如何确定目标图像、模拟器物理步数和模型预测步数一致？
- [ ] `[P0]` 为什么不同 latent 的 MSE 不能直接比较？你采用了什么替代指标？
- [ ] `[P0]` 你如何保证两个模型评测公平？哪些条件无法完全统一？
- [ ] `[P0]` 你如何区分世界模型预测失败和 CEM 优化失败？
- [ ] `[P0]` 哪些 OOD 实验是未见初始状态，哪些是动作执行扰动？
- [ ] `[P1]` 你用什么证据证明风险估计真的有用？
- [ ] `[P1]` PETS / MOPO 已经有 uncertainty-aware planning，你的项目究竟新增了什么？
- [ ] `[P0]` 如果最终改进没有提升，你的研究结果是什么？是否有可信负面结论？

## 11.2 简历写法模板（完成前不可当成既有成果）

**项目名**：Visual Latent World Models for Robust Goal-Conditioned Planning

- **技术任务**：基于 DINO-WM 与 LeWM 实现动作条件视觉潜在世界模型训练及 CEM/MPC 目标规划，在 Push-T 上建立可复现的预测与闭环评测协议。
- **机制分析**：在固定初始条件、数据覆盖与分布偏移控制下，分析多步预测误差、模型外推与规划失败之间的关联，形成错误类别及真实执行案例。
- **方法拓展（仅在完成并验证后填写）**：设计/验证 `[具体机制]`，在 `[N 个测试 episodes]`、`[M 个种子]` 上使 `[OOD 指标]` 从 `[x]` 变化至 `[y]`，额外规划开销 `[z]`；如未改善如实报告原因。

**简历不写**：未训练的模型声称从头训练、把官方模型性能当自己的结果、把单步预测实验描述成闭环控制、把通用风险惩罚描述成首创。

***

# 十二、资源索引：按读什么、为什么读来整理

> 建议按此优先顺序阅读，不必在 W1 一口气全部读完。链接为原论文/官方仓库，论文版本与仓库更新可能导致章节编号变化。

| 优先级 | 论文/资源 | 用途 | 链接 |
| --- | --- | --- | --- |
| `[P0]` | DINO-WM（ICML 2025） | 冻结预训练表征、动作条件动力学、CEM 规划 | [论文](https://proceedings.mlr.press/v267/zhou25t.html) / [代码](https://github.com/gaoyuezhou/dino_wm) / [项目](https://dino-wm.github.io/) |
| `[P0]` | LeWorldModel（2026） | 端到端 JEPA、SIGReg、低维预测规划 | [论文](https://arxiv.org/abs/2603.19312) / [代码](https://github.com/lucas-maes/le-wm) / [项目](https://le-wm.github.io/) |
| `[P0]` | What Drives Success... JEPA-WMs（2025/2026） | 动作条件、历史帧、多步训练与规划设计的已有系统结论 | [论文](https://arxiv.org/abs/2512.24497) / [代码](https://github.com/facebookresearch/jepa-wms) / [权重](https://huggingface.co/facebook/jepa-wms) |
| `[P0]` | DINOv2（2023） | 视觉 Patch 特征与冻结 Encoder | [论文](https://arxiv.org/abs/2304.07193) |
| `[P0]` | LeWM 官方数据说明 | 下载 HDF5、checkpoint、运行与转换说明 | [README](https://github.com/lucas-maes/le-wm#readme) |
| `[P0]` | DINO-WM 官方数据说明 | Push-T 数据与规划 Checkpoint | [README](https://github.com/gaoyuezhou/dino_wm#readme) / [数据镜像](https://huggingface.co/datasets/gaoyuezhou/dino_wm) |
| `[P1]` | PlaNet（ICML 2019） | 经典 latent dynamics + MPC | [论文](https://proceedings.mlr.press/v97/hafner19a.html) |
| `[P1]` | PETS（NeurIPS 2018） | Ensemble 风险估计与轨迹采样 | [论文](https://proceedings.nips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html) |
| `[P1]` | MOPO（NeurIPS 2020） | 离线模型外推与不确定性惩罚 | [论文](https://proceedings.neurips.cc/paper/2020/hash/a322852ce0df73e204b7e67cbbef0d0a-Abstract.html) |
| `[P1]` | stable-worldmodel | LeWM 环境、评测与规划依赖 | [项目](https://github.com/galilai-group/stable-worldmodel)（此依赖仍在快速迭代，需锁定版本） |
| `[P1]` | Cross-Entropy Method 规划改进 | 了解优化器成本和时延对照 | [CoRL 2020 论文](https://proceedings.mlr.press/v155/pinneri21a.html) |
| `[P2]` | Causal-JEPA（ICML 2026） | 对象级动力学与因果建模，可作为未来拓展 | [论文](https://proceedings.mlr.press/v306/nam26c.html) / [代码](https://github.com/galilai-group/cjepa) |

<!--editor-kit-table-meta=%7B%22version%22%3A1%2C%22cells%22%3A%5B%7B%22row%22%3A1%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E8%AE%BA%E6%96%87%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fproceedings.mlr.press%2Fv267%2Fzhou25t.html%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fproceedings.mlr.press%2Fv267%2Fzhou25t.html%5C%22%2C%5C%22linkId%5C%22%3A%5C%22mbmvhQcVQT%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E4%BB%A3%E7%A0%81%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Fgaoyuezhou%2Fdino_wm%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Fgaoyuezhou%2Fdino_wm%5C%22%2C%5C%22linkId%5C%22%3A%5C%22jy9C6RQaxe%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E9%A1%B9%E7%9B%AE%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fdino-wm.github.io%2F%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fdino-wm.github.io%2F%5C%22%2C%5C%22linkId%5C%22%3A%5C%22tQat7oiJgn%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A2%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E8%AE%BA%E6%96%87%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Farxiv.org%2Fabs%2F2603.19312%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Farxiv.org%2Fabs%2F2603.19312%5C%22%2C%5C%22linkId%5C%22%3A%5C%22kW67BnxLOK%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E4%BB%A3%E7%A0%81%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Flucas-maes%2Fle-wm%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Flucas-maes%2Fle-wm%5C%22%2C%5C%22linkId%5C%22%3A%5C%22AVVTkIvOF7%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E9%A1%B9%E7%9B%AE%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fle-wm.github.io%2F%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fle-wm.github.io%2F%5C%22%2C%5C%22linkId%5C%22%3A%5C%22s4Nexww3pW%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A3%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E8%AE%BA%E6%96%87%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Farxiv.org%2Fabs%2F2512.24497%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Farxiv.org%2Fabs%2F2512.24497%5C%22%2C%5C%22linkId%5C%22%3A%5C%22FHW75GnzG7%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E4%BB%A3%E7%A0%81%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Ffacebookresearch%2Fjepa-wms%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Ffacebookresearch%2Fjepa-wms%5C%22%2C%5C%22linkId%5C%22%3A%5C%222YyT1lcera%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E6%9D%83%E9%87%8D%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fhuggingface.co%2Ffacebook%2Fjepa-wms%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fhuggingface.co%2Ffacebook%2Fjepa-wms%5C%22%2C%5C%22linkId%5C%22%3A%5C%22w8FBDIrPVW%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A6%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22README%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Fgaoyuezhou%2Fdino_wm%23readme%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Fgaoyuezhou%2Fdino_wm%23readme%5C%22%2C%5C%22linkId%5C%22%3A%5C%22QrUSKgLqLK%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E6%95%B0%E6%8D%AE%E9%95%9C%E5%83%8F%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fgaoyuezhou%2Fdino_wm%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fgaoyuezhou%2Fdino_wm%5C%22%2C%5C%22linkId%5C%22%3A%5C%22zdxyyoI6ff%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A12%2C%22col%22%3A3%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E8%AE%BA%E6%96%87%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fproceedings.mlr.press%2Fv306%2Fnam26c.html%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fproceedings.mlr.press%2Fv306%2Fnam26c.html%5C%22%2C%5C%22linkId%5C%22%3A%5C%22Bk0Udq6ZgY%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%20%2F%20%22%7D%2C%7B%22insert%22%3A%22%E4%BB%A3%E7%A0%81%22%2C%22attributes%22%3A%7B%22hyperlink%22%3A%22%7B%5C%22href%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Fgalilai-group%2Fcjepa%5C%22%2C%5C%22rawHref%5C%22%3A%5C%22https%3A%2F%2Fgithub.com%2Fgalilai-group%2Fcjepa%5C%22%2C%5C%22linkId%5C%22%3A%5C%222h5YFupg9b%5C%22%7D%22%7D%7D%2C%7B%22insert%22%3A%22%5Cn%22%7D%5D%7D%5D%7D-->

## 12.1 自己阅读/实施时必须补写的日志模板

每读完一篇论文，在 `notes/` 写：

```markdown
# Paper card: <title>
- 任务与输入输出：
- 核心方法（具体预测对象、损失、动作条件）：
- 数据与训练协议：
- 规划器、目标函数、动作执行规则：
- 主要实验及已经成立的结论：
- 论文局限（作者明确指出）：
- 我的新假设（未经验证）：
- 与本项目的可复现配置/改动：
- 仍未理解的问题：
```

每跑一次实验，在 `runs/` 附：完整配置、代码 commit、数据 manifest、运行命令、随机种子、VRAM、硬件、日志和图表。**先确保能独立重现一个 episode，再批量扩大数据量。**

***

## 最终执行建议（供每周复盘）

这一项目的主线不是“把三种模型都训练一遍”，而是：

1. **用 DINO-WM 和 LeWM 掌握两条世界模型实现路线，并得到可运行的自行训练模型；**
2. **用 JEPA-WMs 学习已经被系统验证的模型设计选择，避免重复已有结论；**
3. **通过真实模拟器下的固定配对实验，找到数据覆盖/分布偏移造成的实际失效条件；**
4. **如果识别到了可靠风险信号，再尝试一个明确、成本可控的规划改进；无效时保留可信的负面结论。**

**最低交付**：2 个自训模型 + Push-T 闭环规划 + ID/OOD 表 + rollout/failure 分析 + 可复现仓库。

**理想交付**：在最低交付基础上，增加可信风险诊断 + 受控规划改进 + 统计验证与案例视频。
