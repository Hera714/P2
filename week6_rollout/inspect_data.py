import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')
if sys.argv[1]=='lewm':
    import h5py, hdf5plugin
    with h5py.File(ROOT/'lewm_storage/datasets/pusht_expert_train.h5') as f:
        print('HDF5 attrs',dict(f.attrs))
        for k,v in f.items():
            print(k,v.shape if hasattr(v,'shape') else list(v),v.dtype if hasattr(v,'dtype') else '')
        print('episode lengths',len(f['ep_len']),np.min(f['ep_len']),np.max(f['ep_len']))
        for k in ['state','action','proprio']:
            print(k,'first',f[k][:3])
else:
    import torch
    for split in ['train','val']:
        p=ROOT/'data/pusht_noise'/split
        x=pickle.load(open(p/'seq_lengths.pkl','rb'))
        print(split,type(x),np.shape(x),'min/max',np.min(x),np.max(x))
        for name in ['states','velocities','rel_actions']:
            t=torch.load(p/(name+'.pth'),map_location='cpu');print(name,t.shape)
        print('videos',len(list((p/'obses').glob('episode_*.mp4'))))
    inv=json.loads((ROOT/'runs/week6_rollout/preparation/inventory.json').read_text())
    for split,d in inv['datasets'].items(): print(split,d['horizons'])
