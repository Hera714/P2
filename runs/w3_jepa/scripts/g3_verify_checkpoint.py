import json
import torch

path = '/autodl-fs/data/data/IN-WM/runs/week3/g3/jepa/training/jepa-latest.pth.tar'
checkpoint = torch.load(path, map_location='cpu', weights_only=True)
def scan(value):
    if torch.is_tensor(value):
        return (1, bool(torch.isfinite(value).all()) if value.is_floating_point() or value.is_complex() else True)
    if isinstance(value, dict):
        parts = [scan(v) for v in value.values()]
    elif isinstance(value, (tuple, list)):
        parts = [scan(v) for v in value]
    else:
        return 0, True
    return sum(p[0] for p in parts), all(p[1] for p in parts)
count, finite = scan(checkpoint)
result = {'path':path,'epoch':checkpoint.get('epoch'),'keys':list(checkpoint),
          'tensor_count':count,'all_saved_tensors_finite':finite,
          'optimizer_state_entries':len(checkpoint.get('opt',{}).get('state',{}))}
with open('/autodl-fs/data/data/IN-WM/runs/week3/g3/jepa/checkpoint_verification.json','w') as f:
    json.dump(result,f,indent=2)
print(json.dumps(result))
