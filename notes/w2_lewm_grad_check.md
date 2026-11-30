# Week 2 / B / [P1] — LeWM 单个训练 batch 的 forward/backward 与梯度检查

状态：**已完成，PASS**。执行时间 2026-11-30 11:41–11:44（AutoDL 容器）。

## 1. 任务与结论

在 LeWM 官方训练链路上跑 1 个真实数据的 forward/backward 训练 batch，检查 encoder / predictor 是否有梯度，并确认梯度能真正驱动参数更新。

结论：

- `jepa.JEPA` 全部 **297 个可训练参数张量（18,034,478 参数）都拿到 `grad is not None`**，计算图从 loss 连通到所有子模块；无 NaN / Inf。
- encoder 198/198、predictor 81/81 张量均有 `grad` 对象；encoder 198/198 为**非零**梯度，predictor 首步 15/81 为**非零**（原因见 §4，属 AdaLN-Zero 初始化设计，不是被冻结）。
- `AdamW.step()` 后 285/297 张量参数数值发生变化，`max |Δ| ≈ 5.03e-5`（≈ lr），证明梯度确实进入优化器。
- 加载官方预训练权重 `pusht/lewm` 后，**第 1 步即 297/297 全部非零梯度**；从随机初始化连续训练到**第 2 步**起也全部非零。
- 对照：`eval.py` 中 `model.requires_grad_(False)`，冻结后 `loss.requires_grad == False`——规划阶段完全不建梯度图。

## 2. 环境与复现

```bash
ssh autodl-inwm
conda activate /root/envs/lewm                       # Python 3.10, torch 2.14.1+cu130, RTX 4080 SUPER
export STABLEWM_HOME=/autodl-fs/data/data/IN-WM/lewm_storage
export WANDB_MODE=disabled
cd /autodl-fs/data/data/IN-WM/external/le-wm        # commit 8edfeb3
python /root/inwm-migration/w2_train_grad_probe.py    # 主：1 个 batch
python /root/inwm-migration/w2_train_grad_probe2.py   # 诊断：门控/多步/预训练权重对照
```

脚本与日志同时归档在服务器 `lewm_storage/runs/w2_lewm_official/grad_probe/` 与 GitHub P2 `runs/w2_lewm_official/grad_probe/`。

### 与官方 `train.py` 的接线（逐项一致）

| 环节 | 使用内容 |
| --- | --- |
| 配置 | `config/train/lewm.yaml`：`history_size=3`、`num_preds=1`、`num_steps=4`、`frameskip=5`、`img_size=224`、`embed_dim=192`、`sigreg.weight=0.09`、`AdamW(lr=5e-5, wd=1e-3)` |
| 数据 | `swm.data.load_dataset(...)` + `get_img_preprocessor` + `get_column_normalizer` + `spt.data.transforms.Compose`，`action_encoder.input_dim = frameskip × get_dim("action") = 10` |
| 模型 | `hydra.utils.instantiate(cfg.model)` → 仓库本地 `jepa.JEPA` |
| 损失 | 直接 import `train.py::lejepa_forward`：`pred_loss = (pred_emb - tgt_emb).pow(2).mean()`，`sigreg_loss = SIGReg(emb.transpose(0,1))`，`loss = pred_loss + 0.09 × sigreg_loss` |
| 训练模块 | `spt.Module(model=..., sigreg=SIGReg(...), forward=partial(lejepa_forward, cfg=cfg), optim=...)`；`configure_optimizers()` 覆盖 297/297 张量、18,034,478 参数 |

### 与论文式完整训练的差别（有意缩小到 1 个 batch）

- 数据源改用本地 `pusht_expert_train.h5`（同源专家轨迹，HDF5 打包；训练 yaml 原写 `pusht_expert_train.lance`）。`HDF5Dataset` 返回 1,981,721 个 clip，字段 `pixels / action / proprio / state`。
- `batch_size=4`（官方 128），固定 clip 索引 `[0, 500000, 1000000, 1500000]`，`seed=3072`。
- 主检查用 fp32（官方 `trainer.precision=bf16`），另追加一次 bf16 autocast 数值稳定性检查。
- 不启动 100-epoch `pl.Trainer`，手动执行一次等价于 `training_step` 的 `forward → backward → optimizer.step()`。
- `configure_optimizers()` 脱离 Trainer 调用时无法推断 `warmup_steps/max_steps`（`LinearWarmupCosineAnnealingLR` 报错），探针里显式补了这两个值；优化器超参本身完全取自 `cfg.optimizer`。真实 Trainer 会自己填充，**不是仓库 bug**。

真实 batch 形状：`pixels (4,4,3,224,224)`、`action (4,4,10)`、`proprio (4,4,4)`、`state (4,4,7)`，均为 fp32、无 NaN。

## 3. 主探针结果（1 个 forward/backward batch）

损失：`pred_loss=0.180508`，`sigreg_loss=1.450990`，`loss=0.311097`（全部 finite）；`loss.grad_fn = AddBackward0`。
耗时：forward+backward 0.58 s，峰值显存 812 MB。全局梯度 L2 范数 **1.219204**。

| 子模块 | 参数量 | 可训练张量 | grad≠None | 非零梯度张量 | 梯度 L2 | NaN/Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `encoder` (ViT-tiny/14) | 5,501,376 | 198 | 198 | **198** | 0.73713 | 0 |
| `predictor` (ARPredictor, 6 层) | 10,791,360 | 81 | 81 | **15** | 0.02372 | 0 |
| `action_encoder` | 156,206 | 6 | 6 | 0 | 0.0 | 0 |
| `projector` | 792,768 | 6 | 6 | 6 | 0.38103 | 0 |
| `pred_proj` | 792,768 | 6 | 6 | 6 | 0.89295 | 0 |
| **合计** | **18,034,478** | **297** | **297** | 225 | **1.21920** | 0 |

判据 `PASS=True`：`encoder_has_grad / predictor_has_grad / all_trainable_tensors_receive_grad / all_finite / losses_finite` 全部为真。

梯度范数最大的参数（说明信号确实进到 ViT 底层和投影头）：
`encoder.embeddings.patch_embeddings.projection.weight = 0.345`、
`pred_proj.net.3.weight = 0.811`、`projector.net.3.weight = 0.364`。

`AdamW.step()` 后：285/297 张量发生变化，`max |Δ| = 5.03e-5`；encoder / predictor / projector / pred_proj 的模块内最大变化均约 `5.0e-5`，action_encoder 仅 `2.98e-8`。
注意 285 > 225 是因为 AdamW 的解耦权重衰减也会改动「梯度为 0 但权重非 0」的参数；真正由梯度驱动的更新集中在 225 个非零梯度张量。

### 代码层观察

- `lejepa_forward` 中 `tgt_emb = emb[:, n_preds:]` **没有 `.detach()`**：next-embedding prediction 的 target 分支同样把梯度回传给 encoder；SIGReg 承担防 collapse 的作用。这与评测路径相反——`LeWM.criterion` 里 goal embedding 显式 `.detach()`。
- encoder 的梯度来自 `pred_loss`（含 target 分支）+ `sigreg_loss` 两路；predictor 只经 `pred_loss`；action_encoder 经 predictor 的 AdaLN 条件 `c`；`projector / pred_proj` 中的 `BatchNorm1d` 在 `train()` 模式下正常参与。
- 对照 DINO-WM：其 encoder 是冻结的 DINOv2 + 离散 token / decoder 路径；LeWM 是端到端可训练 encoder。本次检查正是这一区别的运行时证据。

## 4. 为什么首步有 72 个张量梯度恰好为 0（诊断探针）

`module.py::ConditionalBlock.__init__` 把最后一层 AdaLN 调制器零初始化：

```python
nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
```

实测 6 层 `predictor.transformer.layers.*.adaLN_modulation` 的 weight/bias absmax **全为 0**。AdaLN-Zero 让残差块初始为恒等映射，代价是第 1 步 `gate=0`，动作条件 `c` 被乘成 0 → predictor 内部 attention/MLP 分支以及 action_encoder 的梯度精确为 0（但 `grad` 张量存在，说明图是连通的，不是参数被冻结或 `detach`）。

连续 5 步在同一真实 batch 上训练（每步都 `optimizer.step()`）：

| step | loss | encoder 非零 | predictor 非零 | action_encoder 非零 | action_encoder 梯度 L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.31110 | 198/198 | 15/81 | 0/6 | 0 |
| 2 | 0.25393 | 198/198 | **81/81** | **6/6** | 2.12e-4 |
| 3 | 0.22402 | 198/198 | 81/81 | 6/6 | 3.43e-4 |
| 4 | 0.20273 | 198/198 | 81/81 | 6/6 | 4.44e-4 |
| 5 | 0.18656 | 198/198 | 81/81 | 6/6 | 4.76e-4 |

第 1 步 AdaLN 的 bias 已拿到梯度并被更新，`SiLU(bias) ≠ 0` 后 gate 打开，第 2 步起条件路径全部通了，loss 也稳定下降。

**官方预训练权重对照**：`swm.wm.utils.load_pretrained("pusht/lewm")` → `LeWM`，18,034,478 参数 / 297 张量 `requires_grad=True`；6 层 gate 的 weight absmax 已是 0.093–0.120（不再为 0）。用同一个 batch 跑 1 步：

- loss `0.233371`（pred `0.176526`，sigreg `0.631616`）
- **297/297 张量全部非零梯度**：encoder L2 `4.2672`、predictor `0.7178`、action_encoder `0.1482`、projector `1.5633`、pred_proj `0.5733`

### bf16 数值稳定性（官方 `precision: bf16`）

追加一次 `torch.autocast(cuda, bfloat16)` 的 forward/backward：loss `0.274958` finite，297 张量 grad 非 None，`NaN/Inf = 0`，encoder L2 `0.5012`、predictor L2 `0.0189`。SIGReg（随机投影 + 三角函数统计量）在 bf16 下没有出现数值爆炸。

### 冻结对照

`model.requires_grad_(False)` + `model.eval()` 后再跑同一 forward：`requires_grad_any=False`、`loss.requires_grad=False`。即 `eval.py` 的规划链路完全不反传；训练与评测的梯度行为是互斥的两种状态。

## 5. 判据澄清

- 若「有梯度」按 PyTorch 严格定义（`p.grad is not None`，即参数在计算图内）：**297/297 满足，P1 通过**。
- 若要求「梯度数值非零」：随机初始化模型的**第 1 步**只有 225/297 满足；这是 AdaLN-Zero 的设计副作用，**第 2 步或加载官方权重后 297/297 全部满足**。已用两个独立实验确证，不是链路缺陷。

## 6. 已知限制

- 只跑 1 个（外加诊断用的 5 步）真实 batch，未启动 100-epoch Lightning 训练；不能据此讨论收敛或最终精度。
- 5 步连续检查重复使用同一个 batch，仅用于验证门控打开，不代表泛化训练。
- batch_size 4 / fp32 主检查，与官方 128 / bf16 不同；bf16 只做了数值稳定性 sanity check。
- 数据源为 HDF5 打包而非训练 yaml 里的 `.lance`；两者是同源专家轨迹的不同序列化（详见 `notes/data_contract.md`）。
- 官方权重是 transformers 4.x → 5.x 键名映射后加载（见 `lewm_setup_checkpoint.py`），参数量与结构一致，Week 2 官方评测已验证可用。

## 7. 产物清单

| 文件 | 说明 |
| --- | --- |
| `w2_train_grad_probe.py` | 主探针：官方配置 + 真实 batch + 1 次 forward/backward/step + 梯度统计 + 冻结/bf16 对照 |
| `w2_train_grad_probe2.py` | 诊断探针：AdaLN-Zero 检查 + 连续 5 步 + 官方预训练权重对照 |
| `w2_train_grad_probe.log` / `.json` | 主探针日志与结构化结果 |
| `w2_train_grad_probe2.log` / `.json` | 诊断探针日志与结构化结果 |
| `w2_grad_precheck.py` | 前置检查：Hydra 配置 / HDF5 加载 / transform / batch shape / 模型实例化 |
