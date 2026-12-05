"""Native Push-T tensors/slicing, restricted by whole-group manifests."""
import json
from pathlib import Path
import numpy as np
from datasets.pusht_dset import PushTDataset
from datasets.traj_dset import TrajSubset,TrajSlicerDataset
ROOT=Path('/autodl-fs/data/data/IN-WM')

def load(transform,n_rollout=None,data_path=None,normalize_action=True,split_ratio=.9,
         num_hist=0,num_pred=0,frameskip=0,with_velocity=True,coverage='100'):
    spec=json.loads((ROOT/'splits/coverage_30_100_v1.json').read_text())
    coverage=str(coverage)
    if coverage not in ['30','100']:raise ValueError('Coverage must be30 or100')
    full=PushTDataset(data_path=str(ROOT/'data/pusht_noise/train'),transform=transform,
        normalize_action=normalize_action,with_velocity=with_velocity)
    train=TrajSubset(full,spec[f'train{coverage}_episodes']);dev=TrajSubset(full,spec['dev_episodes'])
    datasets={k:TrajSlicerDataset(v,num_hist+num_pred,frameskip) for k,v in [('train',train),('valid',dev)]}
    assert not set(train.indices)&set(dev.indices)
    return datasets,dict(train=train,valid=dev)
