"""Diagnostic follow-up for W2-B-P1.

probe1 showed: all 297 trainable tensors have grad != None, but at init
`action_encoder` grads are exactly 0 and only 15/81 predictor tensors are
non-zero. Hypothesis: AdaLN-zero conditioning gates are initialised to zero
(ConditionalBlock.adaLN_modulation[-1].weight/bias == 0), so the action
conditioning path is multiplied by 0 on the very first step.

This script:
  A. verifies the zero-init of adaLN_modulation final layers,
  B. runs 5 consecutive real-batch training steps and tracks when the
     conditioning path starts receiving non-zero gradients,
  C. repeats the check with the OFFICIAL pretrained pusht/lewm checkpoint,
     i.e. the model state after real training.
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
JSON_OUT = "/root/inwm-migration/w2_train_grad_probe2.json"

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

def log(*a):
    print(*a, flush=True)

torch.manual_seed(3072)
torch.cuda.manual_seed_all(3072)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
R = {"task": "explain zero init gradients / multi-step and pretrained control", "device": DEV}

with initialize_config_dir(version_base=None, config_dir=os.path.join(REPO, "config", "train")):
    cfg = compose(config_name="lewm", overrides=[
        "subdir=grad_probe2", "num_workers=0", "loader.batch_size=4",
        "loader.num_workers=0", "loader.persistent_workers=false",
        "loader.prefetch_factor=null", "loader.pin_memory=false",
        "trainer.precision=32", "trainer.devices=1",
        "data.dataset.name=" + H5,
    ])

dcfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
name = dcfg.pop("name")
ds = swm.data.load_dataset(name, transform=None, cache_dir=None, **dcfg)
trs = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
with open_dict(cfg):
    for col in cfg.data.dataset.keys_to_load:
        if not col.startswith("pixels"):
            trs.append(get_column_normalizer(ds, col, col))
    cfg.model.action_encoder.input_dim = ds.frameskip * int(ds.get_dim("action"))
ds.transform = spt.data.transforms.Compose(*trs)
batch = torch.utils.data.DataLoader(
    torch.utils.data.Subset(ds, [0, 500000, 1000000, 1500000]),
    batch_size=4, shuffle=False, num_workers=0,
).__iter__().__next__()
batch = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in batch.items()}
log("BATCH_SHAPES", {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)})


class Wrap:
    """Lightning-less host for the official lejepa_forward (log_dict is a no-op)."""
    def __init__(self, model):
        self.model = model
        self.sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(DEV)
    def log_dict(self, *a, **k):
        return None


def brief(model):
    out = {}
    for n, m in model.named_children():
        tot = gnone = nz = 0
        l2 = 0.0
        for _, p in m.named_parameters():
            if not p.requires_grad:
                continue
            tot += 1
            if p.grad is None:
                continue
            gnone += 1
            norm = float(torch.linalg.vector_norm(p.grad.detach().float()))
            l2 += norm ** 2
            if norm > 0:
                nz += 1
        out[n] = {"grad_not_none": gnone, "nonzero": nz,
                  "total": tot, "l2": round(l2 ** 0.5, 8)}
    return out


def step(wrap, model, opt, tag):
    opt.zero_grad(set_to_none=True)
    out = lejepa_forward(wrap, {k: (v.clone() if torch.is_tensor(v) else v)
                                for k, v in batch.items()}, "train", cfg)
    out["loss"].backward()
    st = brief(model)
    opt.step()
    line = {"tag": tag, "loss": float(out["loss"].detach()),
            "pred_loss": float(out["pred_loss"].detach()),
            "sigreg_loss": float(out["sigreg_loss"].detach()), "grads": st}
    log("STEP_RESULT", json.dumps(line))
    return line


# ------------------------------------------------------------------ A
model = hydra.utils.instantiate(cfg.model).to(DEV).float().train()
gates = []
for n, m in model.named_modules():
    if n.endswith("adaLN_modulation") and hasattr(m, "__getitem__"):
        try:
            last = m[-1]
            gates.append({"name": n,
                          "weight_absmax": float(last.weight.detach().abs().max()),
                          "bias_absmax": float(last.bias.detach().abs().max())})
        except Exception:
            pass
R["adaln_zero_init"] = gates
log("ADALN_ZERO_INIT", json.dumps(gates[:3]), "num_layers", len(gates),
    "all_zero", all(g["weight_absmax"] == 0 and g["bias_absmax"] == 0 for g in gates))

# ------------------------------------------------------------------ B
wrap = Wrap(model)
opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.optimizer.lr),
                        weight_decay=float(cfg.optimizer.weight_decay))
R["multi_step"] = [step(wrap, model, opt, f"scratch_step_{i + 1}") for i in range(5)]

# ------------------------------------------------------------------ C
try:
    pre = swm.wm.utils.load_pretrained("pusht/lewm")
    pre = pre.to(DEV).float().train()
    log("PRETRAINED_OK", type(pre).__name__,
        "params", sum(p.numel() for p in pre.parameters()),
        "requires_grad", sum(p.requires_grad for p in pre.parameters()))
    pgates = []
    for n, m in pre.named_modules():
        if n.endswith("adaLN_modulation") and hasattr(m, "__getitem__"):
            try:
                last = m[-1]
                pgates.append({"name": n,
                               "weight_absmax": float(last.weight.detach().abs().max()),
                               "bias_absmax": float(last.bias.detach().abs().max())})
            except Exception:
                pass
    R["pretrained_gates"] = pgates
    log("PRETRAINED_GATES", json.dumps(pgates[:3]), "num_layers", len(pgates),
        "all_zero", all(g["weight_absmax"] == 0 and g["bias_absmax"] == 0 for g in pgates))
    wrap2 = Wrap(pre)
    opt2 = torch.optim.AdamW(pre.parameters(), lr=float(cfg.optimizer.lr),
                             weight_decay=float(cfg.optimizer.weight_decay))
    R["pretrained_step"] = step(wrap2, pre, opt2, "official_pretrained_step_1")
except Exception as e:
    R["pretrained_step"] = {"error": repr(e)[:500]}
    log("PRETRAINED_FAIL", repr(e)[:500])

with open(JSON_OUT, "w") as fp:
    json.dump(R, fp, indent=2, ensure_ascii=False)
log("JSON_OUT", JSON_OUT)
log("PROBE2_DONE")
