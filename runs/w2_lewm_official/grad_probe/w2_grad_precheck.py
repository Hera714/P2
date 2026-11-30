"""Precheck: can we reproduce train.py's data/model wiring with the local HDF5 dataset?"""
import os
import sys

os.environ["STABLEWM_HOME"] = "/autodl-fs/data/data/IN-WM/lewm_storage"
os.environ["WANDB_MODE"] = "disabled"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO = "/autodl-fs/data/data/IN-WM/external/le-wm"
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
import hydra

import stable_worldmodel as swm
import stable_pretraining as spt
from utils import get_column_normalizer, get_img_preprocessor

H5 = "/autodl-fs/data/data/IN-WM/lewm_storage/datasets/pusht_expert_train.h5"

CFG_DIR = os.path.join(REPO, "config", "train")
overrides = [
    "subdir=grad_probe",
    "num_workers=0",
    "loader.batch_size=2",
    "loader.num_workers=0",
    "loader.persistent_workers=false",
    "loader.prefetch_factor=null",
    "loader.pin_memory=false",
    "trainer.precision=32",
    "trainer.devices=1",
    "data.dataset.name=" + H5,
]
with initialize_config_dir(version_base=None, config_dir=CFG_DIR):
    cfg = compose(config_name="lewm", overrides=overrides)
print("CFG_DATASET", OmegaConf.to_container(cfg.data.dataset, resolve=True))
print("CFG_HISTORY", cfg.history_size, "NUM_PREDS", cfg.num_preds,
      "IMG", cfg.img_size, "EMB", cfg.embed_dim, "SIGREG", OmegaConf.to_container(cfg.loss.sigreg, resolve=True))

dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
name = dataset_cfg.pop("name")
print("DATASET_NAME", name)
try:
    ds = swm.data.load_dataset(name, transform=None, cache_dir=None, **dataset_cfg)
    print("LOAD_DATASET_OK", type(ds).__name__, "len", len(ds))
except Exception as e:
    print("LOAD_DATASET_FAIL", repr(e)[:500])
    ds = swm.data.HDF5Dataset(
        H5, frameskip=dataset_cfg["frameskip"], num_steps=dataset_cfg["num_steps"],
        keys_to_load=dataset_cfg["keys_to_load"], keys_to_cache=dataset_cfg["keys_to_cache"],
    )
    print("HDF5_FALLBACK_OK", type(ds).__name__, "len", len(ds))

print("COLUMNS", ds.column_names)
print("ACTION_DIM", ds.get_dim("action"))
print("FRAMESKIP", ds.frameskip, "NUM_STEPS", ds.num_steps, "SPAN", ds.span)

# same transform chain as train.py
transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
with open_dict(cfg):
    for col in cfg.data.dataset.keys_to_load:
        if col.startswith("pixels"):
            continue
        try:
            normalizer = get_column_normalizer(ds, col, col)
            transforms.append(normalizer)
            print("NORMALIZER_OK", col)
        except Exception as e:
            print("NORMALIZER_FAIL", col, repr(e)[:300])
    cfg.model.action_encoder.input_dim = dataset_cfg["frameskip"] * ds.get_dim("action")
print("ACTION_ENC_INPUT_DIM", cfg.model.action_encoder.input_dim)

try:
    transform = spt.data.transforms.Compose(*transforms)
    ds.transform = transform
    print("COMPOSE_OK", type(transform).__name__)
    item = ds[0]
    print("ITEM_KEYS", sorted(item.keys()))
    for k, v in item.items():
        if torch.is_tensor(v):
            print("ITEM", k, tuple(v.shape), v.dtype, float(v.min()), float(v.max()))
        else:
            print("ITEM", k, type(v).__name__)
except Exception as e:
    print("TRANSFORM_OR_ITEM_FAIL", repr(e)[:800])
    raise

try:
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, shuffle=True, drop_last=True, num_workers=0
    )
    batch = next(iter(loader))
    print("BATCH_OK", {k: (tuple(v.shape), str(v.dtype)) for k, v in batch.items() if torch.is_tensor(v)})
except Exception as e:
    print("BATCH_FAIL", repr(e)[:800])
    raise

try:
    model = hydra.utils.instantiate(cfg.model)
    n = sum(p.numel() for p in model.parameters())
    print("MODEL_OK", type(model).__name__, "params", n)
    print("SUBMODULES", [m for m, _ in model.named_children()])
except Exception as e:
    print("MODEL_FAIL", repr(e)[:800])
    raise
print("PRECHECK_DONE")
