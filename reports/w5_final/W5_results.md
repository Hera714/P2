# W5 完整指标与图像汇总

日期：2026-12-03。来自现有原始评测记录，仅CPU聚合，不新增GPU评测。主实验共1460条运行记录（包括重复预算/seed，不是1460个独立环境样本；工程preflight不计入）。

DINO-WM v1阶段时间含规划、环境评估、绘图及最终评估；v2预算时间含planner内部评估/绘图，排除最终评估。LeWM时间仅同步CEM.solve。JEPA时间含native CEM每轮图像decoder。不得把这些时间直接当作同范围模型速度。

LeWM原20/50/100来自训练源，clip级训练划分不保证这些完整episode未见；共同20例另用DINO验证源。DINO原三组分别来自7条不重叠来源轨迹；共同20例及DINO预算20窗口也来自7条轨迹。LeWM预算为20来源episode×3planner seeds。95%区间按来源episode分组bootstrap，重复seed/相邻窗口不是独立轨迹。

## dino_smoke

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|official|20|7|15/20|75.0%|56.2%–90.0%|120.559|34.843|400.745|1.500|37.500|
|trained|20|7|14/20|70.0%|46.7%–88.9%|136.804|35.119|387.837|1.600|40.000|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|official|26.800|134.000|8040.000|—|—|—|
|trained|31.650|158.250|9495.000|—|—|—|

时间定义：`plan_and_final_eval_seconds`。

- official 失败原因：`{"goal_not_reached_within_budget": 5}`。
- trained 失败原因：`{"goal_not_reached_within_budget": 6}`。

## lewm_smoke

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|20|20|17/20|85.0%|70.0%–100.0%|0.923|0.729|1.441|1.250|28.450|
|lewm_trained|20|20|3/20|15.0%|0.0%–30.0%|1.663|1.664|2.279|1.850|45.950|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|37.500|187.500|11250.000|-4587.526|42.126|20.276|
|lewm_trained|55.500|277.500|16650.000|-9362.089|176.816|24.706|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 3}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 17}`。

## dino_validation

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|official|50|7|45/50|90.0%|80.8%–98.2%|64.936|19.668|400.765|1.240|31.000|
|trained|50|7|42/50|84.0%|70.6%–96.0%|103.857|28.626|387.309|1.480|37.000|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|official|14.220|71.100|4266.000|—|—|—|
|trained|24.000|120.000|7200.000|—|—|—|

时间定义：`plan_and_final_eval_seconds`。

- official 失败原因：`{"goal_not_reached_within_budget": 5}`。
- trained 失败原因：`{"goal_not_reached_within_budget": 8}`。

## lewm_validation

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|50|50|43/50|86.0%|76.0%–94.0%|0.915|0.733|1.477|1.240|28.240|
|lewm_trained|50|50|10/50|20.0%|10.0%–32.0%|1.860|1.791|2.411|1.840|44.320|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|37.200|186.000|11160.000|-4282.823|20.627|6.210|
|lewm_trained|55.200|276.000|16560.000|-8479.566|169.763|21.966|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 7}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 40}`。

## dino_formal

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|official|100|7|87/100|87.0%|82.4%–92.2%|88.585|28.429|402.297|1.320|33.000|
|trained|100|7|76/100|76.0%|70.6%–83.7%|143.188|60.693|387.177|1.660|41.500|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|official|19.510|97.550|5853.000|—|—|—|
|trained|33.160|165.800|9948.000|—|—|—|

时间定义：`plan_and_final_eval_seconds`。

- official 失败原因：`{"goal_not_reached_within_budget": 13}`。
- trained 失败原因：`{"goal_not_reached_within_budget": 24}`。

## lewm_formal

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|100|100|90/100|90.0%|84.0%–96.0%|0.828|0.708|1.418|1.270|29.260|
|lewm_trained|100|100|14/100|14.0%|7.0%–21.0%|1.609|1.644|2.174|1.890|46.170|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|38.100|190.500|11430.000|-4724.792|21.559|5.953|
|lewm_trained|56.700|283.500|17010.000|-9729.074|181.794|17.062|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 10}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 86}`。

## dino_budget_10

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|official|60|7|54/60|90.0%|78.9%–100.0%|32.845|19.775|138.581|1.233|30.833|
|trained|60|7|48/60|80.0%|61.9%–95.2%|47.100|24.570|131.452|1.617|40.417|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|official|6.867|34.333|2060.000|—|16.814|9.031|
|trained|10.683|53.417|3205.000|—|18.665|12.039|

时间定义：`upstream_planner_including_internal_simulator_evaluation_and_rendering`。

- official 失败原因：`{"goal_not_reached_within_budget": 6}`。
- trained 失败原因：`{"goal_not_reached_within_budget": 12}`。

## dino_budget_30

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|official|60|7|53/60|88.3%|74.6%–100.0%|64.279|19.332|408.764|1.233|30.833|
|trained|60|7|51/60|85.0%|66.7%–98.4%|97.311|25.191|389.335|1.467|36.667|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|official|13.900|69.500|4170.000|—|17.508|9.403|
|trained|22.383|111.917|6715.000|—|18.728|10.588|

时间定义：`upstream_planner_including_internal_simulator_evaluation_and_rendering`。

- official 失败原因：`{"goal_not_reached_within_budget": 7}`。
- trained 失败原因：`{"goal_not_reached_within_budget": 9}`。

## dino_budget_60

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|official|60|7|53/60|88.3%|74.6%–100.0%|110.216|19.108|802.841|1.233|30.833|
|trained|60|7|52/60|86.7%|66.7%–100.0%|165.768|24.274|776.034|1.417|35.417|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|official|24.400|122.000|7320.000|—|17.643|9.279|
|trained|38.367|191.833|11510.000|—|18.449|10.633|

时间定义：`upstream_planner_including_internal_simulator_evaluation_and_rendering`。

- official 失败原因：`{"goal_not_reached_within_budget": 7}`。
- trained 失败原因：`{"goal_not_reached_within_budget": 8}`。

## lewm_budget_10

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|60|20|41/60|68.3%|50.0%–85.0%|0.410|0.291|0.631|1.483|35.017|
|lewm_trained|60|20|8/60|13.3%|3.3%–26.7%|0.801|0.800|0.926|1.950|47.233|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|14.833|74.167|4450.000|-5198.031|25.712|6.702|
|lewm_trained|19.500|97.500|5850.000|-8245.469|166.861|25.500|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 19}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 52}`。

## lewm_budget_30

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|60|20|43/60|71.7%|51.7%–90.0%|1.013|0.837|1.838|1.350|32.567|
|lewm_trained|60|20|11/60|18.3%|6.7%–31.7%|2.199|2.376|2.660|1.883|45.400|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|40.500|202.500|12150.000|-5353.332|26.180|8.242|
|lewm_trained|56.500|282.500|16950.000|-8723.388|166.755|28.956|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 17}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 49}`。

## lewm_budget_60

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|60|20|43/60|71.7%|53.3%–88.3%|2.045|1.630|3.477|1.333|32.017|
|lewm_trained|60|20|9/60|15.0%|3.3%–28.3%|4.212|4.594|4.919|1.883|45.267|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|80.000|400.000|24000.000|-5369.225|26.740|9.535|
|lewm_trained|113.000|565.000|33900.000|-9054.655|175.006|27.247|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 17}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 51}`。

## jepa_common20

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|jepa_official|20|7|15/20|75.0%|50.0%–91.7%|349.328|349.258|349.602|3.000|75.000|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|jepa_official|90.000|450.000|27000.000|24.020|33.184|13.240|

时间定义：`CEM_calls_including_native_decoding`。

- jepa_official 失败原因：`{"goal_not_reached_within_budget": 5}`。

## lewm_common20

|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|lewm_official|20|7|17/20|85.0%|57.1%–100.0%|1.109|0.726|2.234|1.450|33.500|
|lewm_trained|20|7|1/20|5.0%|0.0%–11.5%|2.968|3.035|3.878|2.900|72.300|

|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|
|---|---:|---:|---:|---:|---:|---:|
|lewm_official|43.500|217.500|13050.000|-6106.809|31.265|9.401|
|lewm_trained|87.000|435.000|26100.000|-18360.323|342.302|23.248|

时间定义：`synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment`。

- lewm_official 失败原因：`{"eval_budget_exhausted": 3}`。
- lewm_trained 失败原因：`{"eval_budget_exhausted": 19}`。

## dino 预算配对变化（相对30次迭代）

|模型|对照预算|n|救回|丢失|成功率净差|95%分组区间|
|---|---:|---:|---:|---:|---:|---|
|official|10|60|1|0|+1.67百分点|+0.00至+5.00百分点|
|trained|10|60|0|3|-5.00百分点|-11.67至+0.00百分点|
|official|60|60|0|0|+0.00百分点|+0.00至+0.00百分点|
|trained|60|60|1|0|+1.67百分点|+0.00至+5.00百分点|

## lewm 预算配对变化（相对30次迭代）

|模型|对照预算|n|救回|丢失|成功率净差|95%分组区间|
|---|---:|---:|---:|---:|---:|---|
|lewm_official|10|60|1|3|-3.33百分点|-10.00至+3.33百分点|
|lewm_trained|10|60|4|7|-5.00百分点|-20.00至+8.33百分点|
|lewm_official|60|60|2|2|+0.00百分点|-6.67至+6.67百分点|
|lewm_trained|60|60|1|3|-3.33百分点|-10.00至+3.33百分点|

## 结论边界

- DINO自训10000更新预算、冻结DINOv2、无decoder；LeWM best9500更新，训练总10000更新；JEPA为official-pretrained / different-training-data参考。均不代表已完成完整官方训练预算。
- 30→60迭代：DINO官方无变化，自训净增1/60；LeWM官方净增0/60，自训净减2/60。未观察到足以解释模型差距的稳健大幅收益，不据此证明模型必错或搜索已最优。
- 不同预算的60次运行是同20案例×3seed，不能按60独立来源计算泛化区间。DINO只7来源，统计与推广尤其有限。
- 共同20参考行沿用DINO smoke而非新增DINO结果：DINO官方15/20、自训14/20；LeWM官方17/20、自训1/20；JEPA15/20。跨模拟器状态、decoder、replan和早停不同，不作严格模型排名。
- DINO记录initial_state含请求重置语义，LeWM是实际环境状态；另以CPU回放实际DINO初始核验时12/20在1e-5内一致，余下仍有差异。goal重建与DINO旧记录核验容差1e-3。
- DINO/JEPA连续coverage未导出则为null；LeWM score为累计负state_dist，JEPA score为另一原生累计奖励，两者不可直接比。全state_dist含速度，不是位置误差或coverage。
- 图中实测点未拟合/插值；误差棒为95%来源episode分组bootstrap，不说明普遍最优预算。

## 图像

### dino_stages

![dino_stages](dino_stages.png)

[PDF](dino_stages.pdf) / [SVG](dino_stages.svg)

### lewm_stages

![lewm_stages](lewm_stages.png)

[PDF](lewm_stages.pdf) / [SVG](lewm_stages.svg)

### dino_budget_seconds

![dino_budget_seconds](dino_budget_seconds.png)

[PDF](dino_budget_seconds.pdf) / [SVG](dino_budget_seconds.svg)

### dino_budget_calls

![dino_budget_calls](dino_budget_calls.png)

[PDF](dino_budget_calls.pdf) / [SVG](dino_budget_calls.svg)

### lewm_budget_seconds

![lewm_budget_seconds](lewm_budget_seconds.png)

[PDF](lewm_budget_seconds.pdf) / [SVG](lewm_budget_seconds.svg)

### lewm_budget_calls

![lewm_budget_calls](lewm_budget_calls.png)

[PDF](lewm_budget_calls.pdf) / [SVG](lewm_budget_calls.svg)

### common20_reference

![common20_reference](common20_reference.png)

[PDF](common20_reference.pdf) / [SVG](common20_reference.svg)
