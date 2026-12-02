import os,re,json,time
from pathlib import Path
os.environ['STABLEWM_HOME']='/autodl-fs/data/data/IN-WM/lewm_storage'
os.environ['WANDB_MODE']='disabled'
import numpy as np
import h5py,hdf5plugin
import torch
import stable_worldmodel as swm
from torchvision.transforms import v2 as transforms
import stable_pretraining as spt

root=Path('/autodl-fs/data/data/IN-WM'); run=root/'runs/reproduction/lewm/w4_pair_v1'
logs={k:(run/f'{k}.console.log').read_text(errors='replace') for k in ['official','trained']}
def parse(s):
 m=re.search(r'valid starting points found for evaluation\.\s*\[([^\]]+)\]',s)
 assert m
 return [int(x) for x in re.findall(r'\d+',m.group(1))]
ids={k:parse(v) for k,v in logs.items()}; assert ids['official']==ids['trained'] and len(ids['official'])==20
results={}
for label in ids:
 s=(root/'lewm_storage/w4_pair_v1'/f'{label}_results.txt').read_text()
 m=re.search(r"episode_successes': array\(\[([^\]]+)\]",s)
 results[label]=[x=='True' for x in re.findall(r'True|False',m.group(1))]
 assert len(results[label])==20
with h5py.File(root/'lewm_storage/datasets/pusht_expert_train.h5','r') as f:
 cases=[]; images=[]
 for i,index in enumerate(ids['official']):
  state=f['state'][index].tolist(); goal=f['state'][index+25].tolist()
  cases.append(dict(case_index=i,row_index=index,episode_id=int(f['episode_idx'][index]),start_step=int(f['step_idx'][index]),initial_state=state,dataset_goal_state=goal,official_success=results['official'][i],trained_success=results['trained'][i]))
  images.append(f['pixels'][index])
transform=transforms.Compose([transforms.ToImage(),transforms.ToDtype(torch.float32,scale=True),transforms.Normalize(**spt.data.dataset_stats.ImageNet),transforms.Resize(size=224)])
pixels=torch.stack([transform(x) for x in images]).to('cuda')
outputs={}
for label in ['official','trained']:
 model=swm.wm.utils.load_pretrained(f'w4_pair_v1/{label}').to('cuda').eval()
 with torch.no_grad():
  emb=model.encode({'pixels':pixels[:,None]})['emb'].repeat(1,3,1)
  # Action blocks are normalized inputs, ten dimensions = 5 raw XY actions.
  action_dim=model.action_encoder.input_dim if hasattr(model.action_encoder,'input_dim') else 10
  actions=[torch.zeros((20,3,action_dim),device='cuda'),torch.ones((20,3,action_dim),device='cuda'),-torch.ones((20,3,action_dim),device='cuda')]
  preds=[model.predict(emb,model.action_encoder(a))[:,-1] for a in actions]
  diffs=(preds[1]-preds[2]).norm(dim=-1); base=(preds[0]).norm(dim=-1)
  outputs[label]=dict(per_case_l2=diffs.cpu().tolist(),mean_l2=float(diffs.mean()),min_l2=float(diffs.min()),median_l2=float(diffs.median()),mean_relative_to_zero_norm=float((diffs/(base+1e-12)).mean()))
 del model
 print(label,outputs[label]['mean_l2'],flush=True)
report={'case_count':20,'same_sorted_dataset_rows':True,'cases':cases,'action_probe':outputs,'probe_description':'Same real image repeated as 3-frame context; normalized action blocks all +1 vs -1 and zero control; one-step predictor output L2 in each model own latent space. Synthetic repeated history; not real temporal history, not a physical action sweep, not prediction accuracy or cross-model latent comparison.'}
(run/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print('saved',run/'analysis.json',flush=True)
