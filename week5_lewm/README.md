# LeWM W5 后端

沿用 src/adapters 与 src/eval 目录，新增 lewm.py / lewm_runner.py；DINO适配器、runner和历史评测入口保持独立。上游JEPA的encode/predict/rollout和stable-worldmodel CEM/动作缓冲/目标设置均保留，无新训练和机制删减。

公共能力接口按后端声明张量契约：LeWM encode_obs是已预处理pixels字典，predict_next是emb与action_emb历史，predict_rollout使用(B,S,H,A)动作，返回原生info字典。PlannerAdapter持有solver和模型，输入start及goal或包含goal的prepared info，返回原生outputs（含完整动作序列），另记录每次solve耗时/候选数/实际rollout与predict计数。原生policy仍负责预处理、执行缓冲及反标准化。

EpisodeRunner使用原生World.evaluate数据路径，在官方on_step回调外围保存真实state/action/reward/terminated/truncated。每个案例一个环境，seed明确；原生dataset模式wait保持不变，规划视野5、执行5个模型步×action_block5=25基础步，预算50、World时限100，PlanConfig默认history_len=1，不能把训练history3误报为评测history3。

JSONL包含success、score（累计原生reward，即负状态距离之和）、steps、plan_time（同步CEM.solve，不含policy预处理和环境）、model_calls、env_terminated、env_truncated、failure_reason，另记真实初始/目标状态、哈希及位置/角度误差。coverage未导出记null，score不是覆盖率。模型调用按批调用/候选序列分开，不代表FLOPs。

未指定split时可沿用W4窗口做兼容性检查；新三阶段评测通过make_cases.py固定smoke20/validation50/formal100个窗口，每个窗口来自不同episode，三组来源不重叠并排除W4来源。数据均为训练源，不是独立泛化测试；不与W4批量种子缺失的结果混合。CPU检查及三阶段GPU运行已完成；实际配对和G5边界见 docs/w5_status.md。

串行入口：`bash week5_lewm/serial_eval.sh runs/week5_lewm/serial_v1`。先运行一个案例的双权重预检，再依次跑20/50/100对案例。任一步执行异常或实际起始/目标配对不一致都会停止。输出根目录serial.console.log记录总进度，每阶段episodes.jsonl、summary.json、metrics.csv和pair_check.json记录结果；每案例保存轨迹与planner_events。

本地单环境逐案例执行为自定义运行协议，保留官方算法参数；receding_horizon5×action_block5=每25基础控制步replan。训练history3和原生评测history_len1分开记录，不修改官方默认值来假装统一。DINO三轮协议的预算75与LeWM预算50不同，不能直接比较模型快慢或成功率排名。

```bash
cd /autodl-fs/data/data/IN-WM
/root/envs/lewm/bin/python -u week5_lewm/run.py --model both --limit 1 --output runs/week5_lewm/preflight_v1
```

完成后核对两模型实际初始/目标状态一致、所有JSONL/npz字段及终止语义，再扩大到20案例。原始终止字段可以记录，不再用null代替可获得信息。

## 固定预算和更强 CEM

`budget_suite.py --output NEW_DIRECTORY` 顺序执行9组：最大CEM迭代10/30/60 × planner seed offsets 0/100000/200000。每组两权重、固定20个validation窗口，共360次单案例；不使用formal调参。候选300、精英30、视野5、执行25基础步、预算50保持不变；30为baseline，60为更强CEM。提前成功会减少MPC次数，因此实际成本须看计数，不能仅用最大迭代作横坐标。

每组保留JSONL/轨迹/配置/配对检查/summary。最终report/budget_curve_points.csv将三个seed按模型和预算汇总，按来源episode分组bootstrap；report/paired_budget_changes.csv报告相对30迭代的救回、丢失和配对差，summary.json汇总两者。只有20条来源轨迹，不把3个planner seed误当60条独立轨迹。

计时范围与DINO不同，不能直接用两条曲线做纯模型速度排名。额外保存GPU、dtype、参数量和token契约；固定同一模型只改规划预算所得现象也不能直接证明误差来自某一个模块。预算曲线图须在真实数据完成后绘制，不合成点。

套件仅支持整组完成后的跳过：COMPLETE标记的组不重跑；组内中断仍需保留失败目录、检查原因后换新套件输出目录，不能盲目拼接部分JSONL。
