# W6 数据、模型与协议审计

**目的**：核验多步误差测量的比较对象、时间尺度、反馈方式和数据隔离，保证Gate由实际证据支撑。

## 版本与完整推理配置

| 后端/版本 | 实际权重 | SHA256 | 配置 |
|---|---|---|---|
| dino/official | official | `e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5` | [dino_official_measurement.yaml](../configs/rollout/dino_official_measurement.yaml) |
| dino/trained | 9000 best / 10000训练预算 | `b8e830e96a1c7aff68e0378e9adbd99651f1fd27246cf5d923c029771c336806` | [dino_trained_measurement.yaml](../configs/rollout/dino_trained_measurement.yaml) |
| lewm/official | official | `184a65ad57f731814ae9798aab20c9b3a686a5aaad4f17a17486ca262b151ac4` | [lewm_official_model.json](../configs/rollout/lewm_official_model.json) |
| lewm/trained | 9500 best / 10000训练预算 | `fe464be68cf3b4507233e0e2f69066259321c195b09ceba2c58854518aae1b4e` | [lewm_trained_model.json](../configs/rollout/lewm_trained_model.json) |

## 固定窗口与长度排除

主评测使用同一批30窗口/10条val来源、每源3个预先固定位置。115帧是原生保守筛选条件（最远观测索引110，严格端点最小111帧）；下表按该保守规则统计。窗口和精确排除ID见[data/manifests/w6_rollout_eval.json](../data/manifests/w6_rollout_eval.json)，它是canonical清单的验收入口，不是另一套采样。

| Horizon | train合格/排除 | val合格/排除 |
|---|---:|---:|
| 1 | 18685/0 | 21/0 |
| 5 | 18685/0 | 21/0 |
| 10 | 18180/505 | 21/0 |
| 20 | 11009/7676 | 10/11 |

## 输入反馈与实验边界

主实验从控制索引0/5/10的真实历史开始；首预测位于15。此后只输入固定动作、反馈自身预测。DINO的视觉与proprio latent一同反馈，LeWM反馈自身embedding；teacher-forced每步重新使用真实历史，单列。主实验1/5/10/20模型步对应5/25/50/100控制步；控制10Hz、物理100Hz、每控制步10子步，源视频编码30fps另记，不拿播放fps换算物理控制步。

模型配置与测量协议分开保存：DINO measurement配置包含实际has_decoder=false，原始training配置另存。decoder不参与原生latent rollout，此改动仅省去未使用的分配；编码、动作、预测及反馈机制均保留。LeWM model配置是完整推理结构，配合w6.yaml及w6_action_normalizers.json复现本轮输入与归一化，不冒充完整训练管理器配置。原始merged配置文本、权重路径和哈希在week6/model_provenance.json中保留。

## 重放、物理状态与隔离限制

W5两后端各20案例×2权重，80条轨迹均通过逐控制步重放。DINO最大状态偏差0，LeWM约3.05e-5，验收阈值1e-3。接触按实际agent/block碰撞body过滤，排除墙接触。世界模型不新增物体真值输入；物理状态仅作标签、诊断与参考可达性检查。

Probe训练/开发的初始物体配置组分别64/16组，与主评测初始配置不重叠；这是来源代理，不证明完整原始示范谱系隔离。DINO train18685条仅185个初始物体配置组，val21组，组间无相同初始配置。LeWM训练曾采用clip-level划分；官方权重训练曝光未知，W5来源已查看，因此不称新封存的泛化test。两模型保留各自原生预处理/表示，不合并latent排名。

Probe拟合与选参只用train/dev。reports/probe_metrics.csv统一提供dev真实编码和eval真实/预测编码误差；预测编码分free和teacher-forced并带horizon/来源数/区间。dev表参与过alpha选择，不是独立测试；读出误差不可忽略，不将真实与预测读出误差相减当纯动力学误差。

短序列补充离线评测未运行；11条短val源序列只计入长度排除，不冒充20步结果。80条已执行轨迹的有效短horizon诊断另放failure_episode_metrics.csv，初始化为1帧，不与主实验3帧结果混合。初期preparation/inventory.json为历史库存快照，其pending字段不是当前验收状态；以gate_g6_checklist.json为准。

## 验收结论

两后端测量与局部预测/搜索定位分别通过，证据见[失败分析](w6_failure_analysis.md)、[完整报告](week6/README.md)与[Gate核对单](week6/gate_g6_checklist.json)。不据此声称完整示范级泛化、精确Probe或排他性整episode因果解释。
