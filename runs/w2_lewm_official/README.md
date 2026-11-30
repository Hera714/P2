# Week 2 — LeWM 官方基线：指标、配置与产物说明

执行环境：AutoDL 单机容器，RTX 4080 SUPER，2026-11-30。
代码快照见仓库 `le_wm/`（上游 `lucas-maes/le-wm`，commit `8edfeb3`）。
本目录只存**文本指标、配置、日志与 1 个 episode 视频**；大文件见文末「不入库的大文件」。

## 1. 结果速览

| 运行 | episodes | success_rate | evaluation_time | wall | CEM solve time |
| --- | ---: | ---: | ---: | ---: | --- |
| smoke | 2 | **100.0%** (2/2) | 8.50 s | 234 s | 3.3223 s |
| official（README 默认 50ep） | 50 | **92.0%** (46/50) | 100.51 s | 354 s | 30.3138 s（冷）/ 6.9778 s（热） |

- official 失败 episode 索引：`14, 15, 47, 48`。
- `wall` = 脚本启动到退出的真实墙钟时间，含约 230 s 的 44G 数据集加载；`evaluation_time` = `world.evaluate()` 整体（含环境步进、抓帧、视频保存），**不含**数据/模型加载。只有 `CEM solve time` 是纯规划求解耗时。
- `eval_budget=50` 为每局最大环境步数；`receding_horizon=5`、`action_block=5` 表示一次规划执行 `5×5=25` 步，一局约 2 次 CEM。仿真物理时间每步 0.1 s，一局约 5 s。
- 梯度检查（P1，`grad_probe/`）：1 个真实训练 batch，297/297 可训练张量 `grad is not None`，无 NaN/Inf，`loss=0.311097`，`AdamW.step()` 后 285/297 张量更新。详见 `grad_probe/w2_lewm_grad_check.md`。

## 2. 运行配置

实际执行的 Hydra 配置（resolved 前的 config + overrides）在 `config/`：

| 文件 | 对应运行 |
| --- | --- |
| `config/eval_pusht_smoke.yaml` + `eval_overrides_smoke.yaml` | smoke，`10-32-25`，overrides `policy=pusht/lewm`, `eval.num_eval=2` |
| `config/eval_pusht_50ep.yaml` + `eval_overrides_50ep.yaml` | official，`10-39-01`，overrides `policy=pusht/lewm`（`num_eval=50` 为默认） |
| `config/train_lewm.yaml` | 训练配置（P1 梯度检查使用） |
| `config/environment.txt` | Python / 关键包 / GPU 版本 |
| `config/code_commit.txt` | 代码 commit 与快照说明 |

评测关键参数：

```yaml
world:        swm/PushT-v1, num_envs = eval.num_eval, max_episode_steps = 2*eval_budget = 100
solver:       stable_worldmodel.solver.CEMSolver
              num_samples=300, n_steps=30, topk=30, var_scale=1.0, batch_size=1, device=cuda
plan_config:  horizon=5, receding_horizon=5, action_block=5
eval:         num_eval=50, eval_budget=50, goal_offset_steps=25, img_size=224,
              dataset_name=pusht_expert_train, seed=42, policy=pusht/lewm
```

训练关键参数（`config/train/lewm.yaml`）：`history_size=3`、`num_preds=1`、`num_steps=4`、`frameskip=5`、`img_size=224`、`embed_dim=192`、`sigreg.weight=0.09`、`AdamW(lr=5e-5, wd=1e-3)`、`loader.batch_size=128`、`trainer.precision=bf16`、`max_epochs=100`、`seed=3072`。
模型为 `jepa.JEPA`（ViT-tiny/14 encoder + 6 层 ARPredictor），18,034,478 参数。

## 3. 目录说明

```
runs/w2_lewm_official/
├── README.md                 本文件
├── config/                   实际运行配置、环境版本、commit
├── scripts/                  可复现脚本（安装、权重转换、smoke、official）
├── smoke/                    2ep：pusht_results.txt + lewm_smoke_eval.log
├── official/                 50ep：pusht_results.txt + lewm_official_eval.log
│   ├── env_0.mp4             唯一保留的 episode 中间产物（成功 episode）
│   └── EPISODE_VIDEO.txt     说明其余 49 个视频为何不入库、在服务器何处
└── grad_probe/               P1 单 batch 梯度检查（脚本/日志/JSON/报告）
```

**注意**：`eval.py` 用 `open(..., "a")` 追加写 `pusht_results.txt`，因此 `official/pusht_results.txt` 里含前两次 smoke 的历史段落，**最后一段 `eval.num_eval=50` 才是正式结果**。

## 4. 不入库的大文件（按来源获取）

仓库策略：不存权重/数据集/环境等二进制。下表给出服务器上的实际路径与官方来源，均可自行重新获取。路径中的 `$H` = `/autodl-fs/data/data/IN-WM/lewm_storage`（运行时需 `export STABLEWM_HOME=$H`，该变量未写入 `.bashrc`）。

| 资产 | 大小 | 服务器路径 | 来源 / 获取方式 |
| --- | ---: | --- | --- |
| 数据集压缩包 `pusht_expert_train.h5.zst` | 13,136,247,974 B (12.2 GiB) | `$H/datasets/` | HF `quentinll/lewm-pusht`：`https://hf-mirror.com/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst`（官方源 `https://huggingface.co/datasets/quentinll/lewm-pusht`）。国内可设 `HF_ENDPOINT=https://hf-mirror.com`；需断点续传，单连接下载，多连接 aria2 会导致 `Data corruption detected` |
| 解压后 `pusht_expert_train.h5` | 46,300,921,856 B (43.1 GiB) | `$H/datasets/` | 由上一步用 Python `zstandard` 流式解压；18,685 条专家轨迹 / 2,336,736 帧，列 `pixels, action, proprio, state, ep_len, ep_offset, episode_idx, step_idx`。**远超 GitHub 单文件 100 MB 限制** |
| 官方权重 `weights.pt` | 72,290,721 B (69 MiB) | `$H/hf_pusht/` | `https://hf-mirror.com/quentinll/lewm-pusht/resolve/main/weights.pt`（HF 官方 `https://huggingface.co/quentinll/lewm-pusht`）。**注意**：写成 `/models/quentinll/...` 会下成 61 KB HTML，必须用上面的路径 |
| 模型结构 `config.json` | 1,313 B | `$H/hf_pusht/` | `https://hf-mirror.com/quentinll/lewm-pusht/resolve/main/config.json`（已随 `le_wm/` 快照中的配置说明引用；此处为 checkpoint 自带版本） |
| 映射后权重 `weights.pt` | 72,265,441 B | `$H/checkpoints/pusht/lewm/` | 由 `scripts/lewm_setup_checkpoint.py` 生成：transformers 4.x 的 ViT 键名映射到本机 5.20.2（`encoder.layer.`→`layers.`、`query/key/value`→`q_proj/k_proj/v_proj` 等）。`eval.py` 的 `load_pretrained("pusht/lewm")` 实际读这里 |
| `lewm_object.ckpt` | 72,334,837 B | `$H/pusht/` | README 旧转换流程产物（`_object.ckpt` 格式），当前 `eval.py` **不读取**，历史冗余副本 |
| 50 个 episode 视频 | 合计约 0.85 MB | `$H/pusht/env_*.mp4` 与 `$H/runs/w2_lewm_official/official/` | 运行 `eval.py` 自动生成。仓库仅保留 `official/env_0.mp4` 一个代表性 episode，其余 49 个不入库 |
| 原始 Hydra 运行目录 | 小 | `le-wm/outputs/2026-11-30/{10-32-25,10-39-01}/` | 只把 `.hydra/config.yaml` / `overrides.yaml` / `eval.log` 复制进 `config/` 与本目录 |
| conda 环境 `/root/envs/lewm` | 8.4 GiB | 系统盘 | `conda create -p /root/envs/lewm python=3.10` + `pip install "stable-worldmodel[train,env]==0.1.0"`（后有降级，见 `scripts/`）。关键版本见 `config/environment.txt` |
| 代码上游 | 5.9 MB | `$IN-WM/external/le-wm/` | `https://github.com/lucas-maes/le-wm` commit `8edfeb3`；**已作为 `le_wm/` 快照入库，无需另下** |

权重与 checkpoint 合计约 207 MB，虽单文件未超 GitHub 上限，但按仓库「不存二进制权重」的一贯策略统一不上传；需要时用上表 URL 重新下载即可（`config.json` 的 `_target_` 结构已记录在 `le_wm/config/train/model/lewm.yaml` 与 `grad_probe/w2_lewm_grad_check.md` 中）。

## 5. 复现

```bash
# 1) 环境
conda create -p /root/envs/lewm python=3.10
conda activate /root/envs/lewm
pip install "stable-worldmodel[train,env]==0.1.0"   # 见 config/environment.txt 中的实际版本

# 2) 数据与权重：按上表 URL 下载到 $STABLEWM_HOME，解压 h5.zst，
#    再用 scripts/lewm_setup_checkpoint.py 生成 checkpoints/pusht/lewm/
export STABLEWM_HOME=/autodl-fs/data/data/IN-WM/lewm_storage
export MUJOCO_GL=egl
export WANDB_MODE=disabled

# 3) 评测（在 le_wm/ 代码目录）
python eval.py --config-name=pusht.yaml policy=pusht/lewm eval.num_eval=2   # smoke
python eval.py --config-name=pusht.yaml policy=pusht/lewm                    # official 50ep
# 或直接跑 scripts/lewm_smoke_eval.sh、scripts/lewm_official_eval.sh

# 4) 训练 batch 梯度检查
python grad_probe/w2_train_grad_probe.py
python grad_probe/w2_train_grad_probe2.py
```

评测输出落在 `$STABLEWM_HOME/pusht/`（不是 `$STABLEWM_HOME/checkpoints/`），即 `cfg.policy` 的父目录；`scripts/*eval.sh` 会把视频、日志、结果再归档到 `$STABLEWM_HOME/runs/w2_lewm_official/{smoke,official}/`。

## 6. 关联文档

- `notes/data_contract.md` — DINO-WM 与 LeWM 的数据字段 / 任务定义对比
- `notes/w2_lewm_grad_check.md` — P1 单训练 batch 梯度检查报告
- `runs/w1_results_summary.md` — Week 1 DINO-WM 基线
