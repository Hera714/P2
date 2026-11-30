# JEPA-WMs 训练吞吐与 G3 Gate

设备 RTX 4080 SUPER 32,760 MiB，驱动 595.91.07；JEPA-WMs commit `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`，PyTorch 2.7.0+cu126。单卡训练从头初始化 JEPA 预测器，加载 DINOv2 预训练编码器并冻结，batch 8、BF16、官方双步 rollout、AdamW、原损失和原数据预处理。原论文配置为 4 节点 × 8 GPU，每卡 batch 8；本次是单卡有效 batch 8 的工程短跑，非原多卡训练结果。

| 测量 | 结果与口径 |
|---|---|
| 优化更新 | 200；逐步记录 0–199 全部 loss 为有限值，起始 8.04076，结束 0.44030 |
| 训练吞吐 | 200 个循环记录的迭代 wall 时间合计 63.46 s，约 **3.15 次更新/s**；不包含模型、worker 启动和 checkpoint 保存 |
| 稳定阶段吞吐 | 首末 loss 记录间 199 次间隔、55.91 s，约 3.56 更新/s；不应与包括首步预热的 3.15 混用 |
| 显存 | 训练日志 `max_memory_allocated` 四舍五入约 8,500 MiB；`nvidia-smi` 曾采样到 10,378 MiB，采样值不是严格峰值 |
| 单卡粗略预算 | 按 3.15 更新/s，200 更新约 63.5 s、1 万更新约 53 分钟的循环计算时间；实际租赁时间需要另加启动、数据读取、保存和评估等。本次启动 worker 约 5 分钟 |
| 恢复 | 第 200 更新后 `jepa-latest.pth.tar` 保存 epoch 1；官方代码恢复预测器、proprio encoder、优化器与 scaler，再在 epoch 2 第 0 次完成一次优化更新，loss 0.45169，有限 |
| 检查点数值 | 安全读取 376 个已保存张量均有限，优化器有 94 条 state；结果 `runs/week3/g3/jepa/checkpoint_verification.json` |

## 可复现配置与限制

实际配置 `runs/week3/g3/jepa/train_config.yaml`，脚本 `runs/week3/g3_jepa_train_wrapper.py`，记录 `runs/week3/g3/jepa/step_metrics.jsonl`、`jepa_train_retry.log`、`jepa_resume.log`。为构造可保存和恢复的短跑，将每 epoch 次数由数据集长度改为 200，保持 50 epochs 配置；因此 scheduler 的迭代尺度也发生变化。关闭 W&B 与本地媒体记录，且第一 epoch 保存后停止、不启动周期规划评估。以上是工程验证，不代表训练收敛或完整论文复现。

200 步每步检查的是训练 loss；保存时检查了所有模型与优化器张量，但没有逐步扫描全部中间张量和梯度。恢复后只证明实际执行了下一次更新，恢复后的第 201 步没有另存独立 checkpoint。初次及恢复测试在按计划提前退出时均出现 DataLoader worker aborted 和 NCCL 未显式销毁的清理警告；发生在检查点保存/恢复后更新之后，应在未来长跑中修复正常退出方式。进程最终退出，GPU 显存释放。

官方 `training/log_r0.csv` 表头和训练行的字段有错位；训练 wall 时间按源码传入的第 5 列解析，逐步 loss 和索引以独立 `step_metrics.jsonl` 为准，勿按 CSV 表头推断其他列。

## Gate 判断

**JEPA-WMs 的 G3 工程短跑通过：**200 次更新的 loss 均为有限值，checkpoint 中保存的张量均有限，且成功恢复模型及优化器并执行一次有限损失更新；单卡吞吐已实测。结论限于上述短跑和检查口径，不证明每个中间张量/梯度、其他硬件或更长训练均无 NaN/Inf。

此前规划测量：单 episode、CEM horizon 6 / 300 候选 / 30 轮，单次动作优化 143.23 秒、episode 163.64 秒；状态解码器经用户同意关闭、图像解码器启用。规划吞吐和训练吞吐不可混用。
