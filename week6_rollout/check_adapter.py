import argparse,json
import numpy as np
import torch
from extract import ROOT,Dino,LeWM

p=argparse.ArgumentParser();p.add_argument('--backend',required=True);a=p.parse_args()
torch.set_num_threads(2)
adapter=(Dino if a.backend=='dino' else LeWM)('trained',device='cpu')
c=json.loads((ROOT/'data/manifests/w6/rollout_eval.json').read_text())['cases'][0]
with np.load(ROOT/'runs/week6_rollout/inputs'/(c['case_id']+'.npz')) as z:
    obs=adapter.obs(z)
    actions=((torch.from_numpy(z['action']).float()-adapter.am)/adapter.ast).reshape(1,22,10)
    with torch.inference_mode():
        encoded=adapter.encode(obs)
        adapted=adapter.rollout(obs,actions)
        if a.backend=='dino':direct=adapter.model.rollout({k:v[:,:3] for k,v in obs.items()},actions)[0]
        else:direct={'embedding':adapter.model.rollout({'pixels':obs['pixels'][:,:3].unsqueeze(1)},actions.unsqueeze(1),history_size=3)['predicted_emb'][:,0]}
        delta=max(float((adapted[k]-direct[k]).abs().max()) for k in adapted)
        assert delta==0
result=dict(backend=a.backend,device='cpu',native_vs_shared_adapter_max_abs=delta,
    features={k:list(v.shape) for k,v in encoded.items()},rollout={k:list(v.shape) for k,v in adapted.items()})
(ROOT/'reports/week6'/f'{a.backend}_shared_adapter_check.json').write_text(json.dumps(result,indent=2))
print(result,flush=True)
