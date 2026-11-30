import json
import hydra
import torch
from omegaconf import OmegaConf

root = '/autodl-fs/data/data/IN-WM'
cfg = OmegaConf.load(root + '/lewm_storage/checkpoints/week3_benchmark/config.yaml')
model = hydra.utils.instantiate(cfg.model)
path = '/root/.cache/stable-pretraining/runs/20261130/122902/2387627e566d/checkpoints/epoch=0-step=100.ckpt'
ckpt = torch.load(path, map_location='cpu', weights_only=True)
weights = {k[len('model.'):]: v for k, v in ckpt['state_dict'].items() if k.startswith('model.')}
result = model.load_state_dict(weights, strict=True)
assert ckpt['global_step'] == 100
assert all(torch.isfinite(v).all().item() for v in model.state_dict().values() if v.is_floating_point())
result = {'checkpoint': path, 'global_step': ckpt['global_step'],
          'strict_load': True, 'model_state_entries': len(weights),
          'optimizer_states': len(ckpt['optimizer_states']), 'all_model_weights_finite': True}
with open(root + '/runs/week3/lewm/reload_check.json', 'w') as f: json.dump(result, f, indent=2)
print(json.dumps(result))
