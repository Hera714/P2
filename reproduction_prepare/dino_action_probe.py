import json
import os
import pickle
from pathlib import Path
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
import plan
from preprocessor import Preprocessor
from utils import move_to_device, seed

root=Path('/autodl-fs/data/data/IN-WM')
out=root/'runs/reproduction/dino_pair_v1'
with open(out/'official/plan_targets.pkl','rb') as f: targets=pickle.load(f)
seed(99)
results={}
for label,base,filename in [('official',root/'checkpoints/outputs/pusht','model_latest.pth'),('trained',root/'runs/reproduction/dino','model_best.pth')]:
    cfg=OmegaConf.load(base/'hydra.yaml')
    _,dsets=hydra.utils.call(cfg.env.dataset,num_hist=cfg.num_hist,num_pred=cfg.num_pred,frameskip=cfg.frameskip)
    dataset=dsets['valid']
    prep=Preprocessor(action_mean=dataset.action_mean,action_std=dataset.action_std,
        state_mean=dataset.state_mean,state_std=dataset.state_std,
        proprio_mean=dataset.proprio_mean,proprio_std=dataset.proprio_std,transform=dataset.transform)
    model=plan.load_model(base/'checkpoints'/filename,cfg,cfg.num_action_repeat,device=torch.device('cuda:0'))
    model.eval()
    obs=move_to_device(prep.transform_obs(targets['obs_0']),torch.device('cuda:0'))
    original=targets['gt_actions'].to('cuda:0')
    alternate=original.roll(1,dims=0)
    with torch.no_grad():
        z1,_=model.rollout(obs_0=obs,act=original)
        z2,_=model.rollout(obs_0=obs,act=alternate)
    diff=(z1['visual'][:,-1]-z2['visual'][:,-1]).flatten(1)
    baseline=z1['visual'][:,-1].flatten(1)
    dp=(z1['proprio'][:,-1]-z2['proprio'][:,-1]).flatten(1)
    results[label]=[{'case_id':i,'normalized_action_l2':float((original[i]-alternate[i]).norm().cpu()),
        'visual_latent_l2':float(diff[i].norm().cpu()),'visual_latent_relative_l2':float((diff[i].norm()/(baseline[i].norm()+1e-12)).cpu()),
        'proprio_latent_l2':float(dp[i].norm().cpu())} for i in range(len(original))]
    del model,z1,z2
    torch.cuda.empty_cache()
with open(out/'action_response.json','w') as f:json.dump({'comparison':'same initial observation; dataset action sequence vs another case sequence; no ground-truth counterfactual','results':results},f,indent=2)
print(json.dumps(results,indent=2))
