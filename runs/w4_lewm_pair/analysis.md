# W4 LeWM 配对与动作响应分析

两次日志中20个排序数据行索引完全一致；权重之外共同配置相同。两组实际配对结果见下方逐案例表。

|case|episode|start step|official|trained|initial position difference|initial angle deg|
|---:|---:|---:|---|---|---:|---:|
|0|1639|42|True|False|185.90|81.75|
|1|1694|61|True|False|108.30|14.25|
|2|1820|15|True|False|174.56|48.28|
|3|2636|2|True|False|204.58|90.30|
|4|3838|139|True|False|97.50|1.39|
|5|8235|23|False|False|241.13|3.12|
|6|8314|1|True|False|329.70|0.00|
|7|8486|51|True|True|150.01|9.85|
|8|9864|65|True|True|39.15|1.00|
|9|10117|151|True|True|156.74|10.35|
|10|12221|66|True|False|151.80|0.64|
|11|12961|46|True|True|101.84|32.08|
|12|13303|94|True|False|99.25|0.61|
|13|13586|57|True|False|112.48|1.45|
|14|14108|58|True|False|195.42|16.57|
|15|14327|51|True|False|133.93|7.53|
|16|14526|150|True|True|71.35|0.00|
|17|15701|58|True|False|197.65|16.53|
|18|16019|98|True|False|183.82|5.40|
|19|18054|50|True|False|146.75|29.70|

配对结果：双方成功 5，仅官方成功 14，仅自训成功 0，双方失败 1。

位置差为数据初始状态与对应+25帧目标的前四维联合距离，包含agent和T物体，不是执行后误差；状态单位/解释按数据契约，不推断成功阈值。

Same real image repeated as 3-frame context; normalized action blocks all +1 vs -1 and zero control; one-step predictor output L2 in each model own latent space. Synthetic repeated history; not real temporal history, not a physical action sweep, not prediction accuracy or cross-model latent comparison.

官方平均L2 10.5511，自训平均L2 5.4561；latent坐标/尺度不可跨模型直接比较。所有20例在该测试中非零；不证明所有动作有效、响应正确或模型因果准确。

20例来自 pusht_expert_train 数据，非独立验证集；不应用失败窗口筛除正式测试。固定随机seed不能排除模型随机性或数据覆盖影响，样本少，不给失败状态下因果归因。
