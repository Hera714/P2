# LeWM W4 训练、配对规划和 G4 证据

2026-12-02。官方和自训 LeWM 使用各自权重、同一个评测入口/数据/种子/规划配置；不与 DINO-WM 的不同协议成功率直接比较。

## 训练

自训 encoder/predictor 从头初始化，采用 L_pred + 0.09 SIGReg；配置 batch 128、bf16、AdamW lr=5e-5、weight_decay=0.001、history=3、frameskip=5、seed=3072。原预算10000次优化更新已完成，不是100 epochs完整预算。训练因关机从检查点恢复；loss CSV 需按实际恢复点分段拼接，不能保留回退后重复步。best为第9500步，last为第10000步。系统盘原始ckpt已复制到共享文件盘并逐字节校验：

`runs/reproduction/lewm/checkpoints/completed_step10000/{best,last}.ckpt`。

DINO对应训练输出：`runs/reproduction/dino/checkpoints/{model_best,model_latest}.pth` 和 `runs/reproduction/dino/{training_best,training_last}.pth`。两模型权重均保留服务器，不上传GitHub。

## LeWM 同协议配对评测

评测 `eval.py`、Push-T数据集 `pusht_expert_train`、seed42、20个采样窗口、目标偏移25基础步、eval_budget50、horizon5、receding_horizon5、action_block5、CEM候选300、精英30、迭代30；GPU为RTX 4080 SUPER 32GB。自训使用第9500步best。两日志20个排序数据行索引完全一致；实际reset后状态未逐项保存，不能声称已验证环境重置结果逐项相同。

|模型|成功|world.evaluate批量耗时|
|---|---:|---:|
|官方权重|19/20|29.493秒|
|自训best|5/20|46.269秒|

两者都成功5，仅官方成功14，仅自训成功0，两者都失败1。耗时为20个环境批量评估整体耗时，非单episode规划延迟。结果采自训练数据文件，属于训练源窗口上的smoke结果，不能解释为独立测试泛化。权重训练数据的完整对应和官方训练时长尚未核实，不能单独归因于训练数据、时长、预处理或优化器；当前自训预算和真实配置见上，二者评测预处理使用同一入口。

动作响应检查：20个真实起始图像各自重复为3帧上下文，输入标准化全+1与全-1动作块；两个模型全部样本预测latent差异非零。官方平均L2=10.551，自训=5.456，latent空间/尺度不可直接横比；合成静态历史不能证明真实历史预测准确。后续需真实连续历史、真实动作和预测-执行对照。

失败初始状态已完整保存在 analysis.json/analysis.md。自训失败15例数据起点至+25帧目标四维位置联合距离均值170.85，成功5例均值103.82；仅描述该样本，不作因果结论。所有难例保留，不能据此排除正式测试。

## G4 状态

DINO和LeWM两个自训权重都完成真实环境规划并存在成功案例，G4“两个模型能完整规划”的工程门槛通过。DINO同协议详细结果与限制见下方DINO既有报告；LeWM与DINO环境、目标和规划协议不同，不能混合成功率比较。完整官方预算训练、跨模型统一协议及独立测试泛化仍未完成。

LeWM日志中两次写入同一视频目录，第二次运行覆盖同名视频；不得将现存视频误标为官方模型视频。核心评测配置、成功向量、逐案例分析和指标归档于 `runs/w4_lewm_pair/`；中间视频留服务器或清理，不作为证据唯一来源。
