# W6 运行与产物

服务器项目根目录：`/autodl-fs/data/data/IN-WM`。DINO环境`/root/envs/dino_wm`，LeWM环境`/root/envs/lewm`。两模型GPU阶段串行，当前本轮全部GPU工作已经完成。

## 已完成协议

- `prepare.py`冻结train/dev/eval清单及RGB/state/action缓存；64/16初始物体配置组用于Probe，30窗口/10来源用于完整20步预测。清单内容变化时拒绝覆盖。
- `extract.py`保留原生编码/预测和动作归一化，显式复用W5 ModelAdapter；原始GPU提取代码快照保存在`runs/week6_rollout/preparation/extract_as_run.py`。最终代码仅增加CPU设备选择和共享适配器调用，`check_adapter.py`已验证原生/适配器输出差为0。
- `analyze.py`只用train/dev拟合、选ridge；`shared_probe.py`给完全相同的DINO视觉编码拟合一个共享视觉Probe。融合Probe另列。`verify.py`检查首步对齐、有限性、来源和实际checkpoint步数。
- `replay.py`读取W5实际动作，不启动规划，逐步核验state；原生接触回调不区分墙，额外按arbiter body过滤agent/block，同时调用原回调，不改物理。
- `failure_extract.py`沿真实执行动作预测，保留W5单帧初始化；规范化零动作对照是训练均值动作，不是物理零动作。
- `paired_failure.py`按预定成败组合选择首例，两个模型版本预测同一真实动作序列；用于诊断，不加入正式成功率。
- `ranking.py`在CPU比较第一MPC块实际动作与原始可达参考动作；先模拟核验可达性，再比较各模型原生预测/真实代价。只有预测模型就是原动作产生模型时，才允许归因其搜索差距。LeWM原生代价为192维平方误差求和；早期保存的每维均值精确乘192还原，并在JSON记录换算。
- `plot.py`从实际CSV/JSON生成PNG/PDF/SVG；`figure_qa.py`调用本地figure审计工具。`build_report.py`汇总正式报告和分组关联。

## 重现命令顺序

以下命令为复现说明，本轮产物已存在。新实验使用新输出目录；不覆盖冻结清单和已完成结果。长序列缓存保留服务器即可。

```bash
cd /autodl-fs/data/data/IN-WM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu
/root/envs/dino_wm/bin/python -u week6_rollout/prepare.py

# GPU：串行
/root/envs/dino_wm/bin/python -u week6_rollout/extract.py --backend dino --output runs/week6_rollout/extraction_v1/dino
/root/envs/lewm/bin/python -u week6_rollout/extract.py --backend lewm --output runs/week6_rollout/extraction_v1/lewm

# CPU
/root/envs/lewm/bin/python -u week6_rollout/analyze.py --input runs/week6_rollout/extraction_v1 --output reports/week6
/root/envs/lewm/bin/python -u week6_rollout/shared_probe.py
/root/envs/lewm/bin/python -u week6_rollout/verify.py
/root/envs/dino_wm/bin/python -u week6_rollout/replay.py --backend dino
/root/envs/lewm/bin/python -u week6_rollout/replay.py --backend lewm

# GPU：串行
/root/envs/dino_wm/bin/python -u week6_rollout/failure_extract.py --backend dino
/root/envs/lewm/bin/python -u week6_rollout/failure_extract.py --backend lewm
/root/envs/dino_wm/bin/python -u week6_rollout/paired_failure.py --backend dino
/root/envs/lewm/bin/python -u week6_rollout/paired_failure.py --backend lewm

# CPU：不需要GPU
CUDA_VISIBLE_DEVICES= /root/envs/dino_wm/bin/python -u week6_rollout/ranking.py --backend dino
CUDA_VISIBLE_DEVICES= /root/envs/lewm/bin/python -u week6_rollout/ranking.py --backend lewm
/root/envs/dino_wm/bin/python week6_rollout/metadata.py
/root/envs/lewm/bin/python week6_rollout/finalize_server.py
```

核心数值案例由`runs/week6_rollout/failure_prediction/{dino,lewm}`复制到`reports/week6/failure/{dino,lewm}`后，可在服务器或本地执行`build_report.py`。

```bash
python week6_rollout/build_report.py
python week6_rollout/plot.py --root . --audit-dir <figure-audit-tools-directory>
python week6_rollout/figure_qa.py --scripts <figure-audit-tools-directory>
```

`build_report.py`会先基于已导出的W5参考JSON及本地数值案例重算预算配对变化、接触时序与来源敏感性，再生成研究章节并整合README，全程CPU。需要重新导出W5参考记录时，在保有原始W5运行目录的服务器执行`python week6_rollout/research_analysis.py --export-w5`；这只读取已完成记录，不启动评测。补充统计分别见`w5_budget_paired_transitions.csv`、`contact_event_summary.csv`、`error_success_sensitivity.csv`。

绘图额外需要matplotlib、numpy及figure审计工具；分析需要scipy。权重、数据、RGB/latent大缓存不属于核心Git产物。状态报告不混跨latent排名，不将W5来源称为新封存test，不根据诊断结果筛掉正式难例。

## 推送后的缓存精简

`cleanup.py`只有确认指定Git提交已在origin/main，且核心文件逐字节匹配归档后才允许`--apply`。清理冗余smoke NPZ，并将DINO主评测的完整视觉token缓存精简为逐模型步的raw/标准化MSE、原有池化特征、proprio、状态等。Probe训练/开发特征、预测/真实池化特征和20个模型步的全部误差均保留，`analyze.py`可在CPU上重建报告。

原始逐token的首步完全一致检查保存为历史`contract_checks.json`。缓存精简后`verify.py`会明确要求重新提取原始缓存才可重做完整逐token检查，不会用弱检查替代它。重提取时指定新的输出目录，避免覆盖已有记录。世界模型权重、数据、W5轨迹、W6闭环物理轨迹、Probe、配置及报告图不在删除范围。
