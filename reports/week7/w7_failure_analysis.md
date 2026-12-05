# W7：失败与机制诊断

这份报告想回答“模型为什么没有完成任务”。我们先重放真实执行过的动作，再比较模型预测和真实结果。这里挑出的案例用于分析原因，不能把它们的占比当成所有失败的原因比例。

## 目的与取样规则

完整正式集的成功率与终态位置/朝向残差见主报告；这些残差只描述失败表现。本报告进一步检查固定实际动作的预测残差，以及同起点下已执行首个动作块与预先可达参考动作的原生目标代价。

按预登记规则，在每个权重的ID/OOD成功组合、每个条件的官方/自训成功组合中取字典序首例，缺失组合不补造。该样本用于定位局部问题，不能作为全部失败的机制比例。

## 可核查证据

| 模型 | 条件 | 案例 | 全episode成功 | 重放最大误差 | 实际动作预测长度 | 最小定位 |
|---|---|---|---|---|---|---|
| dino_cov100 | id | formal_000_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov100 | id | formal_001_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_cov100 | id | formal_002_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_cov100 | id | formal_008_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov100 | ood | formal_000_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov100 | ood | formal_001_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov100 | ood | formal_002_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_cov100 | ood | formal_008_0 | True | 0 | 10 | 局部模型代价排序错误 |
| dino_cov30 | id | formal_000_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_cov30 | id | formal_000_1 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov30 | id | formal_001_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov30 | id | formal_002_1 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_cov30 | ood | formal_000_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov30 | ood | formal_000_1 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_cov30 | ood | formal_001_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_cov30 | ood | formal_002_1 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | appearance | formal_000_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | appearance | formal_004_0 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_official | appearance | formal_004_1 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | appearance | formal_023_1 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_official | execution | formal_000_0 | True | 3.05e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | execution | formal_001_1 | False | 3.05e-05 | 15 | 执行偏差或模型排序错误，待区分 |
| dino_official | execution | formal_004_1 | True | 1.53e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | execution | formal_023_1 | False | 3.05e-05 | 15 | 局部已知候选搜索差距 |
| dino_official | id | formal_000_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | id | formal_001_1 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | id | formal_004_0 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_official | id | formal_008_0 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_official | id | formal_023_1 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_official | id | formal_026_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | ood | formal_000_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | ood | formal_001_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | ood | formal_004_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_official | ood | formal_008_0 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_official | ood | formal_026_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_trained | appearance | formal_000_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | appearance | formal_004_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | appearance | formal_004_1 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_trained | appearance | formal_023_1 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_trained | execution | formal_000_0 | True | 3.05e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | execution | formal_001_1 | True | 3.05e-05 | 10 | 执行偏差或模型排序错误，待区分 |
| dino_trained | execution | formal_004_1 | False | 3.05e-05 | 15 | 局部已知候选搜索差距 |
| dino_trained | execution | formal_023_1 | False | 3.05e-05 | 15 | 局部已知候选搜索差距 |
| dino_trained | id | formal_000_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | id | formal_001_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | id | formal_001_1 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_trained | id | formal_004_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | id | formal_004_1 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_trained | id | formal_023_1 | False | 0 | 15 | 局部已知候选搜索差距 |
| dino_trained | ood | formal_000_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_trained | ood | formal_001_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | ood | formal_001_1 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_trained | ood | formal_004_1 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| dino_trained | ood | formal_008_0 | False | 0 | 15 | 局部模型代价排序错误 |
| dino_trained | ood | formal_026_0 | True | 0 | 5 | 两候选均达标，代价差不构成失败证据 |
| lewm_official | appearance | formal_000_0 | True | 1.5e-05 | 10 | 局部模型代价排序错误 |
| lewm_official | appearance | formal_001_1 | False | 1.52e-05 | 15 | 局部模型代价排序错误 |
| lewm_official | appearance | formal_013_0 | True | 7.53e-06 | 5 | 局部模型代价排序错误 |
| lewm_official | execution | formal_000_0 | True | 1.48e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| lewm_official | execution | formal_001_1 | False | 1.52e-05 | 15 | 执行偏差或模型排序错误，待区分 |
| lewm_official | execution | formal_003_1 | True | 1.44e-05 | 4 | 执行不足25步，候选排序未评 |
| lewm_official | execution | formal_022_0 | False | 1.52e-05 | 15 | 执行偏差或模型排序错误，待区分 |
| lewm_official | id | formal_000_0 | True | 1.5e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| lewm_official | id | formal_000_1 | True | 1.49e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| lewm_official | id | formal_001_1 | False | 1.49e-05 | 15 | 局部模型代价排序错误 |
| lewm_official | id | formal_003_1 | True | 1.49e-05 | 4 | 执行不足25步，候选排序未评 |
| lewm_official | id | formal_010_0 | False | 1.52e-05 | 15 | 局部模型代价排序错误 |
| lewm_official | id | formal_022_0 | False | 1.52e-05 | 15 | 局部模型代价排序错误 |
| lewm_official | ood | formal_000_0 | False | 1.53e-05 | 15 | 局部模型代价排序错误 |
| lewm_official | ood | formal_000_1 | True | 1.52e-05 | 14 | 局部模型代价排序错误 |
| lewm_official | ood | formal_001_1 | False | 1.45e-05 | 15 | 局部模型代价排序错误 |
| lewm_official | ood | formal_003_1 | True | 1.52e-05 | 5 | 两候选均达标，代价差不构成失败证据 |
| lewm_official | ood | formal_010_0 | True | 1.51e-05 | 3 | 执行不足25步，候选排序未评 |
| lewm_trained | appearance | formal_000_0 | False | 2.62e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | appearance | formal_001_1 | False | 1.85e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | appearance | formal_013_0 | True | 6.84e-06 | 0 | 执行不足5控制步，不补造模型步/候选排序 |
| lewm_trained | execution | formal_000_0 | False | 2.66e-05 | 15 | 执行偏差或模型排序错误，待区分 |
| lewm_trained | execution | formal_001_1 | False | 1.5e-05 | 15 | 执行偏差或模型排序错误，待区分 |
| lewm_trained | execution | formal_003_1 | True | 1.51e-05 | 2 | 执行不足25步，候选排序未评 |
| lewm_trained | execution | formal_022_0 | True | 1.48e-05 | 2 | 执行不足25步，候选排序未评 |
| lewm_trained | id | formal_000_0 | False | 2.82e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | id | formal_001_1 | False | 2.28e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | id | formal_003_1 | True | 1.46e-05 | 2 | 执行不足25步，候选排序未评 |
| lewm_trained | id | formal_006_1 | False | 1.52e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | id | formal_022_0 | True | 1.48e-05 | 2 | 执行不足25步，候选排序未评 |
| lewm_trained | ood | formal_000_0 | False | 2.88e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | ood | formal_000_1 | False | 1.47e-05 | 15 | 局部模型代价排序错误 |
| lewm_trained | ood | formal_003_1 | True | 1.5e-05 | 1 | 执行不足25步，候选排序未评 |
| lewm_trained | ood | formal_006_1 | True | 1.5e-05 | 6 | 局部模型代价排序错误 |
| lewm_trained | ood | formal_022_0 | False | 1.51e-05 | 15 | 局部模型代价排序错误 |

## 结论边界

- 已知可达参考动作的预测代价低于已选动作，支持该起点、该首个动作块存在已知候选搜索差距；不证明全局CEM不足，也不证明增加迭代必然改善。
- 预测代价排序与实际端点编码的代价排序相反，支持局部模型代价排序错误；不等于它是完整episode失败的唯一原因。
- 物理可达参考的真实编码代价并不更低时，只能说目标表征/物理标准不一致或存在近似平局，保留不确定；不能从单例把整种表征判为无效。
- 执行噪声条件下，模型接收命令动作而环境执行加噪动作；其排序差异先标执行偏差或模型误差待区分，不直接归因于纯动力学错误。固定动作预测残差始终使用实际执行动作。
- 已执行不足25个控制步的成功案例，不补造后续动作来完成候选比较，明确标ranking_not_assessed。Probe误差边界见probe_metrics.csv；精细接触/物理机制未由本诊断证明。

LeWM重放按正式HDF5的实际float32请求初始化。直接用打包前高精度请求曾在一条接触轨迹累积约0.01485偏差；改用实际请求后该例最大差约1.5e-5，通过原0.001容差。此修正只作用于诊断重放，未改正式案例、结果或阈值。
