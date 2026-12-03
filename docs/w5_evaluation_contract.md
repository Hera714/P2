> Historical preparation/protocol snapshot. GPU execution is now complete; current status and limits: [w5_status.md](w5_status.md).

# W5 两仓库评测契约与统计说明

状态：2026-12-02 CPU工程检查完成；v2/JEPA GPU验收待执行。既有DINO v1结果有效，不将待执行项勾为已完成。

## 输入和安全边界

DINO ModelAdapter.encode_obs接收上游预处理后的图像/proprio，predict_next接收融合latent历史；JEPA encode_obs保留native原始观测处理，predict_next接收context及一个time-major动作步，predict_rollout保留native unroll返回结构。统一的是能力接口，不强行统一不兼容张量。两侧checkpoint均使用本项目已确认的可信权重路径。

源轨迹编号、offset、环境/规划seed固定于manifest。目标由同一来源动作回放构造，回放后保存实际初始/目标状态。跨模拟器仅相同数字reset输入不证明实际状态/目标一致，必须检查差异；不能确认一致时保留任务级参考，不作严格配对模型排名。

原有图像/proprio正常输入保留，真实物体坐标用于重置、成功评估和离线分析，不新增到模型的输入或latent cost。

## 协议与计算

|字段|DINO v2|JEPA参考|
|---|---|---|
|模型|official / self-trained10000|official-pretrained / different-training-data|
|规划视野|5模型步|native6模型步，尾部按steps_left缩短|
|每次执行|5模型步=25基础控制步|native6模型步=30基础控制步，剩余时长按原生逻辑处理|
|实际动作总预算|75基础控制步|75基础控制步|
|目标回放|25基础控制步|25基础控制步（原官方配置为30，显式任务适配）|
|CEM|候选300/精英30/最多10、30或60轮|候选300/精英10/固定30轮|
|早停|保留真实模拟器中间评估辅助成功早停|native done_at_succ=false，不加同类早停|
|decoder|官方有，自训无|按用户确认禁用state，保留image及每轮解码|

JEPA行是task-aligned reference，以上差异全部保留；不是三模型完全相同算法。两个模型调用单位/批大小/latent token数/decoder计算不同，同调用数不能代表同FLOPs。

DINO plan_time是planner完整调用，包含上游内部环境评估/绘图，不含最终eval。candidate_rollout_inference_time只覆盖候选模型rollout同步墙时，包含其中的编码和预测；不能再与嵌套predictor时间重复相加。internal_eval_inclusive_time是内部eval的包含式耗时（模型、模拟器及可视化），不是纯模拟器物理执行时间。JEPA plan_time是native CEM调用，包括每轮image decoding，不包括之后的执行和episode绘图。两侧须分别写清范围，不能拿这两个时间直接作纯模型速度排名。

## 记录字段与缺失值

JSONL保存success、score及定义/缺失原因、steps、plan_time及scope、model_calls对象、env_terminated及缺失原因、failure_reason。位置联合误差/周期角度误差另列；DINO全state_dist含速度，不伪装coverage。JEPA累计环境reward不能和DINO状态距离当同一score排名。

model_calls区分候选rollout批调用、候选序列数、predictor批调用和全部编码/rollout调用；JEPA还包含每轮均值轨迹预测及图像decoder，不能将其漏算后冒充等计算量。当前完整all_*计数范围随native流程不同，跨仓库主要用于审计而非等成本保证。

轨迹保存实际state、环境动作和目标；DINO保留normalized model actions另列environment_actions。env_terminated未从native接口独立导出时记null，JEPA另列合并终止/时限的env_done，不能凭失败/成功猜测terminated。

## 统计和后续GPU门槛

reports/w5_dino_statistics/table_id.csv给出窗口成功率、来源数、trajectory-cluster percentile bootstrap(5000 resamples,seed20261202)、P50/P95；table_paired.csv给出同来源分组的配对差和增减。每个v1 split仅7条来源，结果和区间均受样本覆盖限制；不以单训练seed推断训练稳定性。

固定预算使用20个按来源轮流选定的validation窗口×3planner seeds×2权重×3迭代预算，共360次运行。各预算独立运行、不截断成功轨迹伪造低预算；新时延不与v1混用。实际曲线图须在完成这些真实运行后生成，未运行时不补造图点。

先通过preflight的实际加载/规划及同模型重复reset/goal检查，再启动budget suite或JEPA smoke20。GPU未执行前不能宣称新接口Gate G5或第三模型参考已验收。预检输出仅用于工程验证，不加入正式测试统计。
