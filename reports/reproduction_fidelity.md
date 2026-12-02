# DINO-WM W4 复现与 W5 评测说明

更新：2026-12-02。DINO-WM 主体记录见下文；LeWM与双模型G4状态见文末及 docs/w4_gate_g4.md。

## 模型与训练

当前自训 Dynamics 从头初始化，使用冻结的官方 DINOv2 ViT-S/14。训练目标预算为 10,000 次优化更新，训练 seed=0；实际配置记录 batch=8。它不是官方100 epochs的完整训练，也不按旧准备计划中的有效batch32/累积4报告。

原始训练配置、loss CSV、代码commit及GPU记录保存在 runs/reproduction/dino/。training_best.pth/training_last.pth 为训练状态文件，checkpoints/model_best.pth/model_latest.pth 为模型产物；权重留服务器，不上传仓库。

自训采用用户已确认的无decoder分支，encoder冻结；官方参考配置含decoder。模型输入包含图像和proprio，不是纯image-only。图像224×224，frameskip=5，训练history=3、预测长度=1；实际结构/优化器及归一化以所附真实配置和训练代码为准。best按训练脚本的验证指标选择，未用正式规划结果挑选权重。

训练按既定预算结束并已完成有效规划验证，满足DINO单模型W4核心目标；不据此宣称收敛、完整官方训练复现或跨模型公平性。检查动作响应的原始诊断文件一并保留，但响应本身不证明动力学预测准确。

## 规划协议与结果

当前对比名称：custom_bounded_mpc_v1。official-pretrained 与 self-trained-10000-updates 在同一环境及同一组初始/目标状态配对，环境和planner seeds固定。来源episode及窗口偏移保存在清单中。初始/目标由数据动作回放重建。

规划horizon=5模型步；每轮MPC执行5模型步，即25基础控制步，最多3轮即75基础控制步。CEM候选300、精英30、最多30迭代，保留官方真实模拟器评估及成功早停机制。三轮上限属于自定义协议，不是官方无限MPC协议；本结果不能改名为完整官方协议成绩。

| 集合 | 每模型窗口数 | 官方成功数 | 自训成功数 | 官方平均规划+最终评估秒数 | 自训平均规划+最终评估秒数 |
|---|---:|---:|---:|---:|---:|
| smoke | 20 | 15 | 14 | 120.56 | 136.80 |
| validation | 50 | 45 | 42 | 64.94 | 103.86 |
| formal | 100 | 87 | 76 | 88.58 | 143.19 |

三组均完成对应数量的有效配对；初始/目标状态一致。窗口来自21条原始验证轨迹分成的7/7/7组，同轨迹窗口相关，不能作为170条独立轨迹解释；跨组来源不重叠。时间含中间模拟器评估、最终评估及相关绘图开销，官方/自训decoder差异也会影响开销，不能归因为模型机制本身。

成功沿用环境代码：agent和T物体四维位置联合差<20，角度差<pi/9。连续state_dist包含速度，不是coverage，不能替代成功判据。上游未直接导出的coverage和env_terminated保留null。

## 差距和结论边界

formal中两者均成功68例、仅官方19例、仅自训8例、均失败5例。现有证据支持当前自训模型能有效规划；在此协议及样本上官方成功更多，平均CEM搜索和运行成本更低。不能从结果单独归因于训练时长、batch、优化器、数据覆盖或预处理；这些因素尚无逐因素消融。

自训仅完成10,000 updates、使用batch8和无decoder分支，与官方训练预算/配置有差异。未通过重新训练、改变物理时间尺度或隐去官方机制来伪装一致。未来完整100epochs应新建模型版本复测。

formal_v1已经查看并做案例分析，针对其结果调整方法后的再测标探索性。正式新方法确认应预先冻结参数和新的封存测试方案，统计考虑来源轨迹分组；当前单训练seed不支持训练稳定性的多seed结论。

## 文件和复现入口

服务器：/autodl-fs/data/data/IN-WM。核心训练证据见 runs/reproduction/dino/；W5指标见 runs/week5_dino/*_mpc3_v1/episodes.jsonl 和 provenance.json；case清单见 week5_dino/manifests/。仓库仅保存代码、真实配置、清单、指标和说明，不包含训练数据和大权重。

```bash
cd /autodl-fs/data/data/IN-WM
/root/envs/dino_wm/bin/python -u week5_dino/run.py --split smoke --model both --max-mpc 3 --output runs/week5_dino/smoke_mpc3_new
/root/envs/dino_wm/bin/python week5_dino/summarize.py runs/week5_dino/smoke_mpc3_new
```

脚本依赖服务器上的 external/dino_wm、环境、原始数据和检查点。仓库代码快照用 dino_wm 命名，须按服务器目录布局放置；不是仅clone即可无依赖执行。已有输出目录不覆盖；清理后的旧v1目录只用于查看归档指标，重新运行用新目录。

## G4：双模型工程门槛与 LeWM 复现

DINO-WM 和 LeWM 自训权重均完成真实环境规划并有成功案例，G4 的双模型有效规划工程门槛通过；LeWM 训练和同协议配对细节见 [lewm_w4_fidelity.md](lewm_w4_fidelity.md)。两模型不同评测协议的成功率不能直接横向排名。独立测试泛化、完整100 epochs、统一跨模型协议尚未完成。
