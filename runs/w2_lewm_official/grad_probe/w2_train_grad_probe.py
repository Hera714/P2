"""Week2 / B / [P1]: run ONE real LeWM training batch (forward+backward+step)
and verify encoder / predictor parameters receive finite, non-zero gradients.

Wiring is copied verbatim from le-wm/train.py:
  - hydra config/train/lewm.yaml (model, loss, history_size, num_preds, sigreg)
  - swm.data.load_dataset(...) + spt.data.transforms.Compose(...) transforms
  - lejepa_forward() from train.py  (pred_loss + SIGReg)
  - spt.Module(model=..., sigreg=SIGReg(...), forward=partial(lejepa_forward, cfg=cfg))
  - AdamW(lr=5e-5, weight_decay=1e-3), i.e. cfg.optimizer

Only difference from the paper run: dataset file is the local
pusht_expert_train.h5 (same expert trajectories, HDF5 packaging instead of
.lance), batch_size=4 instead of 128, fp32 instead of bf16 for the main check,
and no Trainer loop (one manual training_step equivalent).
"""
import json
import os
import sys
import time
from functools import partial

os.environ["STABLEWM_HOME"] = "/autodl-fs/data/data/IN-WM/lewm_storage"
os.environ["WANDB_MODE"] = "disabled"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO = "/autodl-fs/data/data/IN-WM/external/le-wm"
H5 = "/autodl-fs/data/data/IN-WM/lewm_storage/datasets/pusht_expert_train.h5"
LOG = "/root/inwm-migration/w2_train_grad_probe.log"
JSON_OUT = "/root/inwm-migration/w2_train_grad_probe.json"

sys.path.insert(0, REPO)
os.chdir(REPO)

import torch
import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
import stable_worldmodel as swm
import stable_pretraining as spt

from train import lejepa_forward
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor

R = {"task": "W2-B-P1 one training batch gradient check"}
def log(*a):
    print(*a, flush=True)

def f(x):
    return float(x)

torch.manual_seed(3072)
torch.cuda.manual_seed_all(3072)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
R["device"] = DEVICE
R["torch"] = torch.__version__
if DEVICE == "cuda":
    R["gpu"] = torch.cuda.get_device_name(0)
log("DEVICE", DEVICE, R.get("gpu", ""))
log("TORCH", torch.__version__)

# ---------------------------------------------------------------- config
CFG_DIR = os.path.join(REPO, "config", "train")
OVERRIDES = [
    "subdir=grad_probe",
    "num_workers=0",
    "loader.batch_size=4",
    "loader.num_workers=0",
    "loader.persistent_workers=false",
    "loader.prefetch_factor=null",
    "loader.pin_memory=false",
    "trainer.precision=32",
    "trainer.devices=1",
    "data.dataset.name=" + H5,
]
with initialize_config_dir(version_base=None, config_dir=CFG_DIR):
    cfg = compose(config_name="lewm", overrides=OVERRIDES)
R["cfg"] = {
    "history_size": cfg.history_size,
    "num_preds": cfg.num_preds,
    "img_size": cfg.img_size,
    "embed_dim": cfg.embed_dim,
    "frameskip": cfg.data.dataset.frameskip,
    "num_steps": OmegaConf.select(cfg, "data.dataset.num_steps"),
    "sigreg_weight": cfg.loss.sigreg.weight,
    "optimizer": OmegaConf.to_container(cfg.optimizer, resolve=True),
    "official_loader": OmegaConf.to_container(cfg.loader, resolve=True),
    "official_trainer": OmegaConf.to_container(cfg.trainer, resolve=True),
    "batch_size_used": 4,
    "precision_used": "fp32 (bf16 autocast sanity check appended)",
}
log("CFG", json.dumps(R["cfg"], ensure_ascii=False))

# ---------------------------------------------------------------- dataset
t0 = time.time()
dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
dataset_name = dataset_cfg.pop("name")
ds = swm.data.load_dataset(dataset_name, transform=None, cache_dir=None, **dataset_cfg)
R["dataset"] = {
    "class": type(ds).__name__,
    "path": str(ds.h5_path),
    "num_clips": len(ds),
    "columns": list(ds.column_names),
    "frameskip": ds.frameskip,
    "num_steps": ds.num_steps,
    "span": ds.span,
    "action_dim_raw": int(ds.get_dim("action")),
}
log("DATASET", R["dataset"])

transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
with open_dict(cfg):
    for col in cfg.data.dataset.keys_to_load:
        if col.startswith("pixels"):
            continue
        transforms.append(get_column_normalizer(ds, col, col))
    cfg.model.action_encoder.input_dim = ds.frameskip * int(ds.get_dim("action"))
R["dataset"]["action_encoder_input_dim"] = int(cfg.model.action_encoder.input_dim)
ds.transform = spt.data.transforms.Compose(*transforms)

# fixed, spread-out clip indices -> reproducible "real" batch
IDX = [0, 500000, 1000000, 1500000]
subset = torch.utils.data.Subset(ds, IDX)
batch = torch.utils.data.DataLoader(subset, batch_size=4, shuffle=False, num_workers=0).__iter__().__next__()
R["batch"] = {
    "indices": IDX,
    "shapes": {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)},
    "dtypes": {k: str(v.dtype) for k, v in batch.items() if torch.is_tensor(v)},
    "nan_in_action_before": int(torch.isnan(batch["action"]).sum()),
}
log("BATCH", json.dumps(R["batch"]))
log("DATA_LOAD_WALL_S", round(time.time() - t0, 2))

# ---------------------------------------------------------------- model + official lightning module
model = hydra.utils.instantiate(cfg.model)
model = model.to(DEVICE).float()
model.train()
R["model"] = {
    "class": type(model).__name__,
    "target": cfg.model._target_,
    "total_params": sum(p.numel() for p in model.parameters()),
    "submodules": {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()},
}
log("MODEL", json.dumps(R["model"]))

# train.py passes the bare scheduler type; Lightning's Trainer normally fills
# warmup_steps/max_steps from estimated_stepping_batches. We call
# configure_optimizers() outside a Trainer, so supply them explicitly here.
# Optimizer hyper-parameters (AdamW, lr, weight_decay) stay exactly cfg.optimizer.
optimizers = {
    "model_opt": {
        "modules": "model",
        "optimizer": dict(cfg.optimizer),
        "scheduler": {
            "type": "LinearWarmupCosineAnnealingLR",
            "warmup_steps": 10,
            "max_steps": 100,
        },
        "interval": "epoch",
    },
}
use_spt_module = False
try:
    lm = spt.Module(
        model=model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs).to(DEVICE),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )
    lm = lm.to(DEVICE).float()
    lm.train()
    use_spt_module = True
    log("SPT_MODULE_OK", type(lm).__name__)
except Exception as e:
    log("SPT_MODULE_FAIL", repr(e)[:400])
    class _Wrap:
        def __init__(self, model):
            self.model = model
            self.sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(DEVICE)
        def log_dict(self, *a, **k):
            return None
    lm = _Wrap(model)
R["spt_module"] = use_spt_module

# optional: check the official optimizer config actually covers model params
try:
    conf = lm.configure_optimizers()
    opts = conf[0] if isinstance(conf, tuple) else conf
    if not isinstance(opts, list):
        opts = [opts]
    cover = sum(len(g["params"]) for o in opts for g in o.param_groups)
    R["optimizer_config"] = {"num_param_tensors": cover,
                             "model_param_tensors": len(list(model.parameters()))}
    log("OPTIMIZER_CONFIG", R["optimizer_config"])
except Exception as e:
    R["optimizer_config"] = {"error": repr(e)[:300]}
    log("OPTIMIZER_CONFIG_FAIL", repr(e)[:300])

batch_dev = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}

# ---------------------------------------------------------------- one training batch
opt = torch.optim.AdamW(model.parameters(),
                        lr=float(cfg.optimizer.lr),
                        weight_decay=float(cfg.optimizer.weight_decay))
opt.zero_grad(set_to_none=True)

before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

t1 = time.time()
out = lm.forward(batch_dev, "train")
loss = out["loss"]
R["losses"] = {k: f(v.detach()) for k, v in out.items() if "loss" in k}
R["losses_finite"] = all(torch.isfinite(v).all().item() for k, v in out.items() if "loss" in k)
log("LOSSES", json.dumps(R["losses"]), "finite", R["losses_finite"])
log("LOSS_REQUIRES_GRAD", bool(loss.requires_grad), "grad_fn", str(loss.grad_fn)[:120])
R["loss_requires_grad"] = bool(loss.requires_grad)

loss.backward()
t2 = time.time()
R["timing"] = {"forward_s": round(t2 - t1, 3)}
if DEVICE == "cuda":
    R["timing"]["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
log("BACKWARD_OK", R["timing"])


def grad_stats(module):
    st = {"trainable_tensors": 0, "grad_not_none": 0, "grad_none": [],
          "zero_grad_tensors": 0, "nonzero_grad_tensors": 0,
          "total_grad_elems": 0, "nonzero_grad_elems": 0,
          "nan_tensors": 0, "inf_tensors": 0, "l2_norm": 0.0, "top": []}
    for n, p in module.named_parameters():
        if not p.requires_grad:
            continue
        st["trainable_tensors"] += 1
        g = p.grad
        if g is None:
            st["grad_none"].append(n)
            continue
        st["grad_not_none"] += 1
        st["total_grad_elems"] += g.numel()
        nz = int(torch.count_nonzero(g))
        st["nonzero_grad_elems"] += nz
        if nz == 0:
            st["zero_grad_tensors"] += 1
        else:
            st["nonzero_grad_tensors"] += 1
        if bool(torch.isnan(g).any()):
            st["nan_tensors"] += 1
        if bool(torch.isinf(g).any()):
            st["inf_tensors"] += 1
        norm = f(torch.linalg.vector_norm(g.detach().float()))
        st["l2_norm"] += norm ** 2
        st["top"].append((n, round(norm, 8)))
    st["l2_norm"] = round(st["l2_norm"] ** 0.5, 8)
    st["top"] = sorted(st["top"], key=lambda x: -x[1])[:5]
    st["clean"] = (st["grad_not_none"] == st["trainable_tensors"]
                   and st["nonzero_grad_tensors"] > 0
                   and st["nan_tensors"] == 0 and st["inf_tensors"] == 0
                   and st["l2_norm"] > 0)
    return st


R["grads"] = {n: grad_stats(m) for n, m in model.named_children()}
R["nonzero_grad_tensors"] = {
    n: {"nonzero": v["nonzero_grad_tensors"], "total": v["trainable_tensors"]}
    for n, v in R["grads"].items()
}
log("NONZERO_GRAD_TENSORS", json.dumps(R["nonzero_grad_tensors"]))
all_norm2 = sum(v["l2_norm"] ** 2 for v in R["grads"].values())
R["global_grad_l2_norm"] = round(all_norm2 ** 0.5, 8)
for n, st in R["grads"].items():
    log("GRAD", n, "trainable", st["trainable_tensors"], "with_grad", st["grad_not_none"],
        "grad_none", len(st["grad_none"]), "nonzero_tensors", st["nonzero_grad_tensors"],
        "nonzero_elems", st["nonzero_grad_elems"], "/", st["total_grad_elems"],
        "nan", st["nan_tensors"], "inf", st["inf_tensors"],
        "l2", st["l2_norm"], "clean", st["clean"], "top", st["top"])
log("GLOBAL_GRAD_L2_NORM", R["global_grad_l2_norm"])

enc, pred = R["grads"]["encoder"], R["grads"]["predictor"]
R["verdict"] = {
    "encoder_has_grad": enc["grad_not_none"] > 0 and enc["l2_norm"] > 0,
    "predictor_has_grad": pred["grad_not_none"] > 0 and pred["l2_norm"] > 0,
    "all_trainable_tensors_receive_grad": all(v["grad_not_none"] == v["trainable_tensors"] for v in R["grads"].values()),
    "all_finite": all(v["nan_tensors"] == 0 and v["inf_tensors"] == 0 for v in R["grads"].values()),
    "losses_finite": R["losses_finite"],
}
R["verdict"]["PASS"] = all(R["verdict"].values())
log("VERDICT", json.dumps(R["verdict"]))

# ---------------------------------------------------------------- optimizer step actually changes weights
opt.step()
with torch.no_grad():
    diffs = {n: f((p.detach() - before[n]).abs().max()) for n, p in model.named_parameters()
             if p.requires_grad and n in before}
R["step"] = {
    "params_changed": sum(d > 0 for d in diffs.values()),
    "params_total": len(diffs),
    "max_abs_delta": max(diffs.values()),
    "per_module_max_abs_delta": {
        m: max([d for n, d in diffs.items() if n.startswith(m + ".")] or [0.0])
        for m in R["grads"]
    },
}
log("STEP", json.dumps(R["step"]))

# ---------------------------------------------------------------- control: eval.py freezes the whole model
model.requires_grad_(False)
model.eval()
with torch.no_grad():
    out_eval = lm.forward(batch_dev, "eval")
R["frozen_control"] = {
    "requires_grad_any": any(p.requires_grad for p in model.parameters()),
    "loss_requires_grad": bool(out_eval["loss"].requires_grad),
    "note": "eval.py sets model.requires_grad_(False): no gradient path at planning time",
}
log("FROZEN_CONTROL", json.dumps(R["frozen_control"]))

# ---------------------------------------------------------------- extra: official bf16 autocast numerical sanity
model.requires_grad_(True)
model.train()
opt.zero_grad(set_to_none=True)
try:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
        out_bf = lm.forward(batch_dev, "train")
    out_bf["loss"].backward()
    st = grad_stats(model)
    R["bf16_sanity"] = {
        "loss": f(out_bf["loss"].detach()),
        "loss_finite": bool(torch.isfinite(out_bf["loss"]).all()),
        "grad_not_none": st["grad_not_none"], "trainable": st["trainable_tensors"],
        "nan_tensors": st["nan_tensors"], "inf_tensors": st["inf_tensors"],
        "encoder_l2": grad_stats(model.encoder)["l2_norm"],
        "predictor_l2": grad_stats(model.predictor)["l2_norm"],
    }
    log("BF16_SANITY", json.dumps(R["bf16_sanity"]))
except Exception as e:
    R["bf16_sanity"] = {"error": repr(e)[:400]}
    log("BF16_SANITY_FAIL", repr(e)[:400])

with open(JSON_OUT, "w") as fp:
    json.dump(R, fp, indent=2, ensure_ascii=False)
log("JSON_OUT", JSON_OUT)
log("PROBE_DONE")
