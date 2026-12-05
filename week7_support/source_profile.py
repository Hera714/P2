"""Read-only CPU profile of the actual offline source and prior training cost."""
import json,pickle
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/autodl-fs/data/data/IN-WM')

def main():
    p=ROOT/'data/pusht_noise/train'
    state=torch.load(p/'states.pth',map_location='cpu').numpy()
    lengths=np.array(pickle.load(open(p/'seq_lengths.pkl','rb')))
    groups={}
    for ep,s in enumerate(state):
        key=','.join(map(str,np.round(s[0,2:5],3)))
        groups.setdefault(key,[]).append(ep)
    first=np.array([state[v[0],0] for k,v in sorted(groups.items())])
    mask=np.arange(state.shape[1])[None,:]<lengths[:,None]
    report=dict(source_episodes=len(state),initial_object_pose_groups=len(groups),
        group_size_quantiles=np.quantile([len(v) for v in groups.values()],[0,.25,.5,.75,1]).tolist(),
        initial_state_quantiles={str(k):np.quantile(first[:,k],[0,.05,.25,.5,.75,.95,1]).tolist() for k in range(5)},
        all_valid_object_x_range=[float(state[:,:,2][mask].min()),float(state[:,:,2][mask].max())],
        all_valid_object_y_range=[float(state[:,:,3][mask].min()),float(state[:,:,3][mask].max())])
    checkpoint=torch.load(ROOT/'runs/reproduction/dino/training_last.pth',map_location='cpu',weights_only=False)
    report['prior_run']=dict(step=checkpoint['step'],micro_seen=checkpoint['micro_seen'],
        accumulation=int(checkpoint['micro_seen']/checkpoint['step']),last_elapsed_seconds=8096.110725164413)
    out=ROOT/'reports/week7';out.mkdir(parents=True,exist_ok=True)
    (out/'source_profile.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
