# W6 预测与状态读出的代码说明

本轮固定两模型各自官方权重和自训best，复用W5适配器所封装的原生接口。主要结果和代码快照见`reports/week6/`及服务器`runs/week6_rollout/preparation/extract_as_run.py`；后续脚本增加CPU设备参数和显式复用共享适配器，不改滚动方程。

- DINO的`VWorldModel.rollout`先编码初始视觉、proprio和动作，后续`predict`取得末帧预测，只替换新动作embedding；视觉与proprio均反馈自身预测。最后一次predict再生成下一状态。因此3帧历史、22组动作产生23帧embedding，后20帧对应本轮目标。
- LeWM的`JEPA.rollout`先对真实图像生成embedding，后续将预测embedding追加到历史并使用真实固定动作；输入历史截为3。它预测CLS状态embedding，不需要image decoder。`criterion`末帧平方误差按embedding维度求和；这和按维均值的latent误差指标只有正数尺度差异，报告明确区分。
- Teacher-forced在每个目标位置重新输入真实历史，free只在初始化用真实历史。两者首步应一致，该不变量已通过实际120个模型/窗口组合检查；不能把沿轨迹的一步指标称为多步自由滚动指标。
- 本轮ridge是额外轻量读出，不改世界模型训练损失。DINO共享视觉-only Probe复用于两个完全相同的冻结视觉encoder；融合视觉/proprio读出因proprio encoder不同另拟合。LeWM从自己的CLS embedding读出。所有Probe只使用固定train/dev分组拟合及选参。
- JEPA-WMs参考代码`app/plan_common/models/state_decoder.py::StateReadoutViT`对视频特征先`detach`，取第一个视角的空间patch，线性投影、加固定位置编码和可学习state token，经Transformer blocks后取state token线性映射到state维度。相机embedding可选。它是额外有监督状态读出，不意味着世界模型自带可靠物理状态。本轮未下载或使用其state head权重，也未替换本轮ridge协议。
- 所有物体真值只用于评估/Probe标签及可达性审计，未提供给原来的latent规划代价。Probe真实编码误差是读出器自身误差，预测编码误差还包含滚动误差及分布偏移；两者不能简单相减解释为纯动力学误差。

长期历史长度问题保留为P2：直接给固定checkpoint改历史长度会同时改变输入契约与训练分布，不能当作已完成的受控消融。W6先报告已证实的误差累积、局部排序错误和已知候选搜索差距，其他机制明确留作待验证。
