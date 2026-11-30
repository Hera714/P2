# Push-T 数据契约：DINO-WM vs LeWM

> 项目：项目二 / Week 2 · `data_contract.md`
> 核验日期：2026-11-30
> 核验方式：直接读取服务器上的真实数据张量 / HDF5，并逐行核对两仓库源码。**本文所有 shape、dtype、常量均为实测值，非文档推测。**

---

## 0. 结论先行（TL;DR）

**这两个仓库用的是同一批 Push-T 专家轨迹，同一个任务定义；差异不在"数据是什么"，而在"数据怎么打包、goal 怎么注入、模型吃什么输入"。**

三条硬证据：

| 证据 | DINO-WM `pusht_noise/train` | LeWM `pusht_expert_train.h5` | 判定 |
|---|---|---|---|
| episode 数 | 18685 | `ep_len` 长度 18685 | 相同 |
| 每集长度 | `seq_lengths.pkl`，逐条比对 | `ep_len` | **`EQUAL_ALL = True`**，总和都是 `2,336,736` 步 |
| 首帧 state | `[423.0, 182.0, 192.67, 335.16, 2.95]` + `velocities=[0,0]` | `[423.0, 182.0, 192.67, 335.16, 2.95, 0.0, 0.0]` | 相同 |
| 首帧动作 | `rel_actions[0]=[14.0,-25.0]`（像素） | `action[0]=[0.14,-0.25]` | **恰好差 `action_scale=100`** |

因此 `data_contract.md` 的核心不是"两份数据对照表"，而是**同一份数据的两种序列化契约 + 两套评测协议**。

⚠️ 这也修正了本项目此前的一个判断：之前记为"两个 repo 的数据集是作者分别采集/划分、任务相同但数据不同"。实测表明 LeWM 的 HDF5 就是 DINO-WM 那份专家轨迹的重新封装（LeWM 无 val 划分，DINO 额外保留 21 条 val）。**数据集本身不是造成两个 checkpoint 评测差异的变量**，差异来自下面的 §4–§6。

---

## 1. 任务定义（两边完全一致，契约可共用）

| 项目 | 定义 | 依据 |
|---|---|---|
| 物理引擎 | pymunk 2D，`dt=0.01`，`control_hz = render_fps = 10` | LeWM `envs/pusht/env.py:25,47` |
| 每个控制步 | `n_steps = 1/(dt*control_hz) = 10` 个物理子步 → **0.1 s 物理时间** | `env.py:314` |
| 动作 | 2 维相对位移，`relative=True`；`target = agent.position + action*action_scale`，`action_scale=100`，PD 控制 `k_p=100, k_v=20` | `env.py:44,48,318-330`；DINO `pusht_dset.py:29,43` |
| **state（7 维）** | `[agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy]` | 两边数值范围一致 |
| **proprio（4 维）** | `[agent_x, agent_y, agent_vx, agent_vy]` = `state[[0,1,5,6]]` | DINO `pusht_dset.py:66,72`；LeWM 实测 min/max 对得上 |
| 图像 | `224 × 224 × 3` uint8 | 两侧实测 |
| 成功判据 | LeWM 实测：`pos_diff = ‖goal_state[:4]−cur_state[:4]‖ < 20` 且 `angle_diff < π/9`（取 `min(a, 2π−a)`）；`reward = −‖goal−cur‖` | `env.py:347-355` |

> ⚠️ **待核验**：DINO-WM 侧成功判定走 `env.check_success()`（`env/venv.py:360` 转发到注册的 gym 环境），本次未逐行定位其阈值实现。上文阈值是 LeWM 源码实测值；在把两侧成功率做数值比较前，应先确认 DINO 侧阈值是否同为 `<20 / <π/9`。**不要默认相等。**

---

## 2. 序列化契约 A：DINO-WM `pusht_noise/`

路径：`/autodl-fs/data/data/IN-WM/data/pusht_noise/{train,val}/`

**定长 padding 张量 + 每集一个 mp4 视频 + 预计算 token。** 所有时序张量统一 pad 到 `246`，真实长度由 `seq_lengths.pkl` 给出（范围 49–246，前 10 条均为 109）。

### train（18685 集）

| 文件 | shape / dtype | 大小 | 语义 |
|---|---|---|---|
| `states.pth` | `(18685, 246, 5)` `float64` | 175.34 MB | 位姿 `[agent_x, agent_y, block_x, block_y, block_angle]` |
| `velocities.pth` | `(18685, 246, 2)` `float64` | 70.14 MB | `[agent_vx, agent_vy]` |
| `rel_actions.pth` | `(18685, 246, 2)` `float64` | 70.14 MB | 相对动作，**像素单位** |
| `abs_actions.pth` | `(18685, 246, 2)` `float64` | 70.14 MB | 绝对目标位置 = state[:2] + rel_actions（实测 `423+14=437`） |
| `seq_lengths.pkl` | `list[int]`，len 18685 | 0.07 MB | 每集真实长度 |
| `obses/` | 18685 个 `episode_XXX.mp4` | 2.02 GB | decord 按帧解码，`(1,224,224,3)`，帧数 = 该集长度 |
| `tokens.pth` | `list[Tensor]`，每项 `(T, 256)` **`int64`** | **4569 MB** | 预计算**离散** token（见下方勘误） |
| `shapes.pkl` | 不存在 | — | 代码 fallback 为全 `'T'` |

**运行时才拼成 7 维**（`datasets/pusht_dset.py`）：
```python
self.states   = torch.load("states.pth").float()          # (N,246,5)
self.proprios = self.states[..., :2].clone()             # (N,246,2)
if with_velocity:                                       # 默认 True
    self.velocities = torch.load("velocities.pth").float()
    self.states   = torch.cat([self.states, self.velocities], -1)      # → 7 维
    self.proprios = torch.cat([self.proprios, self.velocities], -1)    # → 4 维
self.actions = torch.load("rel_actions.pth").float() / 100.0            # 像素 → 归一化单位
```

### val（21 集）

同结构，主要 `float32`；`states.pth (21,246,5)`，`tokens.pth` 4.92 MB，`obses/` 21 个视频。`seq_lengths` 前几条为 `[104,111,161,114,150]`。

**DINO 评测只用 val**：`planning_main()` 里 `dset = dset["valid"]`（`plan.py:450`），`load_pusht_slice_train_val()` 分别读 `data_path/train` 与 `data_path/val`（`pusht_dset.py:137-171`）。

---

## 3. 序列化契约 B：LeWM `pusht_expert_train.h5`

路径：`$STABLEWM_HOME/datasets/pusht_expert_train.h5`（43.12 GB）
来源：HF `quentinll/lewm-pusht`，`pusht_expert_train.h5.zst`（13.1 GB 压缩）。

**单一扁平列式 HDF5，无 padding**；全部 2,336,736 帧首尾相接，靠 `ep_offset` / `ep_len` / `episode_idx` / `step_idx` 切 episode。

| Dataset | shape | dtype | 说明 |
|---|---|---|---|
| `state` | `(2336736, 7)` | float32 | 完整 7 维状态 |
| `proprio` | `(2336736, 4)` | float32 | `state[[0,1,5,6]]` |
| `action` | `(2336736, 2)` | float32 | 已缩放的相对动作（≈ DINO `rel_actions/100`） |
| `pixels` | `(2336736, 224, 224, 3)` | uint8 | **内联原始像素**，chunk `(100,224,224,3)`，带压缩 |
| `episode_idx` | `(2336736,)` | int64 | 行 → episode |
| `step_idx` | `(2336736,)` | int64 | 行 → 集内步号 |
| `ep_len` | `(18685,)` | int32 | 每集长度，min 49 / max 246 / mean 125.06 / **sum 2336736** |
| `ep_offset` | `(18685,)` | int64 | 每集起始行，实测 `[0,109,218,327,436,545,…]` |

**无 train/val 划分**，也无任何预计算 token。eval 直接从这一份数据里随机取起点。

> 读取注意：`pixels` 用 HDF5 插件压缩，裸 `h5py` 直接切片会报 `Can't synchronously read data (can't open directory /usr/local/lib/plugin)`；需先 `import hdf5plugin`。这也是官方 eval 配置把 `keys_to_cache` 限定为 `action/proprio/state` 的原因之一。

---

## 4. 字段映射（可直接用于转换脚本）

| 语义 | DINO-WM 位置 | LeWM 位置 | 换算关系 |
|---|---|---|---|
| 位姿 5 维 | `states.pth[..., :5]` | `state[..., :5]` | **恒等** |
| agent 速度 2 维 | `velocities.pth` | `state[..., 5:7]` | **恒等** |
| 完整 state 7 维 | 运行时 `cat(states, velocities)` | `state` | **恒等** |
| proprio 4 维 | 运行时 `cat(states[..., :2], velocities)` | `proprio` | **恒等** |
| 相对动作 | `rel_actions.pth` | `action` | `DINO / 100 = LeWM` |
| 绝对动作 | `abs_actions.pth` | **无对应列** | `abs = state[:2] + rel` |
| 图像 | `obses/episode_XXX.mp4`（decord 抽帧） | `pixels[row]` | 同为 224×224×3；一个视频编码、一个内联 |
| 视觉 token | `tokens.pth`，`(T,256)` int64 离散码 | **无** | LeWM 端到端训 encoder |
| 长度索引 | `seq_lengths.pkl`（+ pad 到 246） | `ep_len` / `ep_offset`（紧凑拼接） | **逐条相等** |
| split | `train/` 18685 + `val/` 21 | 单文件无划分 | — |

**注意 DINO 的 padding 段不可参与统计**：其 `states.pth` 全张量 min 出现 `[-153, -90.6, -32.84, -1.86, 0]`（含 pad 区），而 LeWM 紧凑数据 `state` 全为正值（min `[46.5, 169.08, 189.89, 257.93, 0.76, -235.79, -157.4]`）。做归一化统计时必须按 `seq_lengths` / `ep_len` 截断有效区间。

---

## 5. 归一化契约（**不兼容**）

| | DINO-WM | LeWM |
|---|---|---|
| 方式 | **硬编码常量**（`pusht_dset.py:14-19`） | `dataset.stats: ${eval.dataset_name}`，`keys_to_cache=[action, proprio, state]`，**现场 fit StandardScaler** |
| action | `mean=[-0.0087, 0.0068]`, `std=[0.2019, 0.2002]` | 现场统计 |
| state(7) | `mean=[236.6155, 264.5674, 255.1307, 266.3721, 1.9584, -2.9303, 2.5431]`<br>`std=[101.1202, 87.0112, 52.7054, 57.4971, 1.7556, 74.8456, 74.1401]` | 现场统计 |
| proprio(4) | 上表 `state` 的第 `[0,1,5,6]` 项 | 现场统计 |
| 图像 | `img_size=224`，`default_transform` | `img_size=224`，ImageNet normalize |

**不能直接把一侧的 scaler 参数套到另一侧**：统计口径（是否含 pad、是否按 episode 加权）不同，且 LeWM 的 fit 结果依赖本次 `num_eval` 采样。

---

## 6. Goal 契约（**语义不等价**）

两边都把目标"送进仿真环境重放"，但路径完全不同。

### DINO-WM（`goal_source="dset"`，`plan.py:200-262`）
1. 从 **val split** 随机取一条轨迹，随机 offset，截 `frameskip*goal_H + 1` 长片段；
2. 取 `init_state = states[offset]`，把该片段的专家动作 `wm_actions` 反归一化后 **`env.rollout()` 在仿真里重放**；
3. `obs_g` = 重放序列**最后一帧观测**，`state_g = rollout_states[:, -1]`；
4. `gt_actions` 保留，作为 planner 的 warm start / 参考轨迹。

配置：`goal_H=5`、`frameskip=5` → 目标距起点 **25 个环境步**。

### LeWM（`config/eval/pusht.yaml` + `eval.py`）
1. 从 `pusht_expert_train` 随机取 `num_eval` 个 `episode_idx` 及对应 `start_steps`；
2. goal = 该 episode 的 `state[start_step + goal_offset_steps]`，`goal_offset_steps=25`；
3. 通过 callables 把 `_set_state(state)` / `_set_goal_state(goal_state)` **注入环境**，由 `swm/PushT-v1` 自己渲染 goal 图；
4. **没有** `gt_actions` warm start。

> ✅ 一个有价值的对齐点：DINO `goal_H(5) × frameskip(5) = 25`，LeWM `goal_offset_steps = 25`。**目标距离是一致的**，这比之前认为的"goal 机制完全不同"更接近。
>
> ⚠️ 但仍不等价：DINO 的目标帧来自**按专家动作重放出来的轨迹末端**，LeWM 的目标图来自**直接 set state 后环境渲染**。前者隐含了专家动作序列，后者只指定终点状态；且 DINO 用 val(21 条)、LeWM 用 train(18685 条)。

---

## 7. latent goal cost 在哪一层计算（Gate G2）

**两边都在 world model 的 latent embedding 空间算 goal cost，且都只取 rollout 的最后一帧、都用 MSE；差异在目标项构成和目标图来源。**

| | DINO-WM | LeWM |
|---|---|---|
| 代码位置 | `planning/objectives.py::create_objective_fn(mode="last")` → `objective_fn_last` | `stable_worldmodel/wm/lewm/lewm.py::LeWM.criterion`（`get_cost` 调用） |
| 被调用处 | `planning/cem.py::CEMPlanner` / `MPCPlanner` 给候选打分 | `solver/cem.py:210` `costs = self.model.get_cost(expanded_infos, candidates)` |
| 公式 | `MSE(z_pred["visual"][:, -1:], z_tgt["visual"]) + α · MSE(z_pred["proprio"][:, -1:], z_tgt["proprio"])`，`α=1`，输出 `(B,)` | `F.mse_loss(pred_emb[..., -1:, :], goal_emb[..., -1:, :].detach())` 后 sum，输出 `(B, S)` |
| 目标表征 | `z_tgt` = 数据集/重放未来帧经**冻结 DINOv2** 编码 + proprio 编码 | `goal_emb` = 注入 env 渲染的 goal 图经**可训练 encoder** 编码，在 `get_cost` 里缓存 |
| 是否含 proprio 项 | **是**，双项加权 | **否**，单一 embedding 距离 |
| 是否在像素空间 | 否（decoder 只用于可视化/重建，不参与 cost） | 否（SIGReg/JEPA 直接约束 embedding） |

补充：LeWM 的 CEM 在 `solver/cem.py:226` 用 `torch.topk(..., largest=False)` 选精英候选；DINO 的 `objective_fn_all` 分支（按 `base**i` 加权所有帧）本项目未启用（`mode="last"`）。

---

## 8. 评测协议对照（为什么成功率不能横向排序）

| 维度 | DINO-WM（本项目 W1） | LeWM（本项目 W2） |
|---|---|---|
| 官方命令 | `plan.py --config-name plan_pusht_local.yaml` | `eval.py --config-name=pusht.yaml policy=pusht/lewm` |
| 数据 split | `val/` 21 条 | 同一份 `pusht_expert_train` 18685 条 |
| episode 数 | 官方 50；本项目 smoke 2 / 正式 10 | 官方默认 50；本项目 smoke 2 / 正式 50 |
| goal 距离 | `goal_H=5 × frameskip=5 = 25` 步 | `goal_offset_steps=25` 步 |
| 回合预算 | 隐含于 `goal_H` / horizon | `eval_budget=50`（`max_episode_steps=100`，取更小者） |
| 规划 | `horizon=5`, `n_taken_actions=5`, CEM `300/topk30/opt_steps30` | `horizon=5`, `receding_horizon=5`, `action_block=5`, CEM `300/topk30/n_steps30` |
| 视觉输入 | 冻结 DINOv2 + 预计算离散 token | 端到端可训练 encoder，原始像素 |
| 归一化 | 硬编码常量 | 现场 fit scaler |
| 本项目结果 | 10 ep：success `1.0` | 50 ep：success `0.92`（46/50） |
| 计时口径 | — | `evaluation_time` = 整个 `world.evaluate()`（含环境步进+抓帧+存视频），**不含** 44G 数据加载；`wall` 为端到端墙钟 |

> 除任务物理外，**至少 6 个变量同时变化**：split、goal 注入方式、归一化、视觉编码器、回合预算、成功判定实现。两个 checkpoint 的成功率只能各自作为"该 repo 官方基线"，**不能比较高低**。

---

## 9. 勘误（修正本项目此前记录）

1. ❌ "DINO state 是 7 维" → 磁盘上是 **5 维 + 2 维速度两个文件**，7 维是 `PushTDataset(with_velocity=True)` 运行时 `cat` 出来的；LeWM 磁盘上直接是 7 维。
2. ❌ "两个 repo 的数据集由作者分别采集/划分，数据本身不同" → **同一批 18685 条轨迹**，LeWM 是其 HDF5 重新封装。
3. ❌ "LeWM 43GB 大是因为像素未压缩" → 更准确：DINO 把图像存成 **mp4 视频编码**（2.02 GB），LeWM 内联 **uint8 原始像素**。
4. ❌ "`tokens.pth` 是预计算 DINOv2 patch 特征" → 实测为 `(T,256)` **int64 离散码**，不是连续浮点特征。
5. ❌ "LeWM goal 是从录像取未来帧、与 DINO 完全不同" → 两边目标距离都是 25 步，且都在仿真里重放/注入；差别在目标图来源（重放末端 vs set-state 渲染）与 split。
6. ❌ "`evaluation_time` 是纯规划循环" → 它包住整个 `world.evaluate()`，含环境步进、逐帧抓图、`save_panel_videos`；仅有 `CEM solve time` 是规划求解本身。

---

## 10. 复验命令（服务器端）

```bash
# 结构与形状
/root/envs/lewm/bin/python    /root/inwm-migration/dc_probe.py       # HDF5 列 / shape / dtype
/root/envs/dino_wm/bin/python /root/inwm-migration/dc_probe_dino.py  # DINO 文件与张量
/root/envs/dino_wm/bin/python /root/inwm-migration/dc_probe2.py      # 数值范围 / token / 视频帧

# 同源铁证（seq_lengths vs ep_len 逐条比对）
# → n_seq 18685 / n_eplen 18685 / EQUAL_ALL True / sum 2336736

# 关键源码
# DINO: external/dino_wm/datasets/pusht_dset.py ; planning/objectives.py ; plan.py:200-300,450
# LeWM: external/le-wm/config/eval/pusht.yaml ; eval.py
#       site-packages/stable_worldmodel/wm/lewm/lewm.py:109-145  (criterion / get_cost)
#       site-packages/stable_worldmodel/envs/pusht/env.py:314-355 (step / eval_state)
#       site-packages/stable_worldmodel/world/world.py:492-562     (_evaluate_from_dataset)
```

---

## 11. 落地结论（给后续实验用）

- **任务层契约可共用**：物理、state/action/proprio 定义、图像分辨率、动作缩放 100、每步 0.1 s。
- **字段层需转换**：若要把一侧数据喂给另一侧，必须做 `5+2→7` 拼接（或拆分）、`rel_actions/100`、pad↔紧凑重索引、视频↔像素转码、以及 scaler 重算。
- **goal 层必须各自声明**：即使距离都是 25 步，来源与注入路径不同，报告中必须写明用的是 `val` 还是 `train`、`goal_H×frameskip` 还是 `goal_offset_steps`。
- **成本函数层是架构对比的真正落点**：`planning/objectives.py` vs `wm/lewm/lewm.py::criterion`——前者冻结特征 + visual/proprio 双项，后者端到端 embedding 单项 + SIGReg 约束。
