# W4 Gate G4 验收（2026-12-02）

状态：双模型有效规划工程门槛通过。两个模型都完成10000次优化更新，不等于完整100epochs训练或统一协议下模型优劣验证。

- [x] DINO-WM独立自训输出：`runs/reproduction/dino/checkpoints/model_best.pth`、`model_latest.pth`；完整训练状态为上一级`training_best.pth`、`training_last.pth`。
- [x] LeWM独立自训输出：`runs/reproduction/lewm/checkpoints/completed_step10000/best.ckpt`（9500步）、`last.ckpt`（10000步）。文件盘副本与系统盘原件已逐字节核验。
- [x] `reports/reproduction_fidelity.md` 汇总双模型状态；`reports/lewm_w4_fidelity.md` 提供LeWM忠实性、配置差异和限制。
- [x] 两个自训模型都完成真实环境规划并有成功案例。LeWM配对20个来源窗口完全一致：官方19/20、自训5/20；DINO三轮自定义协议的smoke为官方15/20、自训14/20，另有50/100对更大评测。

权重仍在服务器，GitHub只保留配置、训练与评测代码、指标、来源清单和报告。上述路径相对于服务器项目 `/autodl-fs/data/data/IN-WM`；不要求将真实产物重命名为旧计划的`checkpoints/dino_custom_*`通配形式。

LeWM评测实际reset后状态未逐项留存，配对证据为相同数据行索引及配置；W5将新增实际状态校验。W4案例来自训练数据源，不是独立泛化测试。LeWM动作响应是重复真实起始图像的合成静态历史检查，只说明候选动作改变会影响预测，不证明动力学准确。DINO与LeWM评测协议和时间范围不同，不混合排名。

本次损失归档使用此前已下载的三个阶段CSV，按真实恢复点拼接，得到10000个有限训练loss和20个验证点。修复后服务器原始metrics.csv读取出现NUL字符，故保留原文件不修改，不将受损原始文件直接当作规范CSV发布；本地先前副本验证完整后用于归档。

后续继续排查失败、帧/动作对齐与优化误差。独立测试泛化、完整预算训练及跨模型公平性需各自证据；Gate G4通过不代替W5或后续研究验收。
