import os,pickle,json,hashlib,subprocess
import numpy as np,h5py,torch
root='/autodl-fs/data/data/IN-WM'; out=root+'/runs/week3'; os.makedirs(out,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
d=root+'/data/pusht_noise'; z=root+'/downloads/pusht_noise.zip'
archive_hash=sha(z)
for split in ('train','val'):
 p=d+'/'+split; lengths=pickle.load(open(p+'/seq_lengths.pkl','rb')); acts=torch.load(p+'/rel_actions.pth',map_location='cpu',weights_only=False)
 episodes=[]; lo=np.full(2,np.inf); hi=-lo
 for i,n in enumerate(lengths):
  a=acts[i,:n].numpy();lo=np.minimum(lo,np.nanmin(a,axis=0));hi=np.maximum(hi,np.nanmax(a,axis=0)); episodes.append({'episode_id':i,'length':int(n),'video':f'obses/episode_{i:03d}.mp4','video_sha256':sha(f'{p}/obses/episode_{i:03d}.mp4')})
 manifest={'dataset':'DINO-WM pusht_noise','split':split,'source_archive':'pusht_noise.zip','source_archive_sha256':archive_hash,'relative_actions_min':lo.tolist(),'relative_actions_max':hi.tolist(),'episodes':episodes}
 with open(out+'/dino_'+split+'_manifest.json','w') as f:json.dump(manifest,f)
 print(split,len(lengths),sum(lengths),lo,hi,flush=True)
p=root+'/lewm_storage/datasets/pusht_expert_train.h5'
with h5py.File(p) as f:
 lengths=f['ep_len'][:]; offsets=f['ep_offset'][:]; a=f['action'][:]; prop=f['proprio']; print('lewm',len(lengths),int(sum(lengths)),np.nanmin(a,axis=0),np.nanmax(a,axis=0),flush=True)
 manifest={'dataset':'LeWM pusht_expert_train','source_file':p,'source_sha256':sha(p),'episodes':[{'episode_id':i,'offset':int(o),'length':int(n)} for i,(o,n) in enumerate(zip(offsets,lengths))],'action_min':np.nanmin(a,axis=0).tolist(),'action_max':np.nanmax(a,axis=0).tolist(),'pixels_shape':list(f['pixels'].shape),'proprio_shape':list(prop.shape)}
 with open(out+'/lewm_manifest.json','w') as g:json.dump(manifest,g)
