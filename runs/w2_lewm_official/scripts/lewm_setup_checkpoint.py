import shutil, torch
from pathlib import Path
import stable_worldmodel as swm

base = Path(swm.data.utils.get_cache_dir())
src = base / "hf_pusht"
ckpt_dir = base / "checkpoints" / "pusht" / "lewm"
ckpt_dir.mkdir(parents=True, exist_ok=True)

sd = torch.load(src / "weights.pt", map_location="cpu", weights_only=False)

# transformers 4.x (weights) -> 5.x (installed) ViT key renaming
def map_key(k):
    if not k.startswith("encoder."):
        return k
    inner = k[len("encoder."):]
    if inner.startswith("embeddings."):
        return k
    inner = inner.replace("encoder.layer.", "layers.", 1)
    inner = inner.replace("attention.attention.query", "attention.q_proj")
    inner = inner.replace("attention.attention.key", "attention.k_proj")
    inner = inner.replace("attention.attention.value", "attention.v_proj")
    inner = inner.replace("attention.output.dense", "attention.o_proj")
    inner = inner.replace("intermediate.dense", "mlp.fc1")
    inner = inner.replace("output.dense", "mlp.fc2")
    return "encoder." + inner

mapped = {map_key(k): v for k, v in sd.items()}
torch.save(mapped, ckpt_dir / "weights.pt")
shutil.copy(src / "config.json", ckpt_dir / "config.json")
print("CKPT_DIR", ckpt_dir)
print("FILES", [(p.name, p.stat().st_size) for p in ckpt_dir.iterdir()])

# verify with the exact function eval.py uses
model = swm.wm.utils.load_pretrained("pusht/lewm")
print("LOAD_PRETRAINED_OK", type(model).__name__)
print("NUM_PARAMS", sum(p.numel() for p in model.parameters()))
