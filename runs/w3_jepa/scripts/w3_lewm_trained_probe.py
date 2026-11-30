import json, os, sys
os.environ['STABLEWM_HOME']='/autodl-fs/data/data/IN-WM/lewm_storage'
os.environ['OPENBLAS_NUM_THREADS']='1'
repo='/autodl-fs/data/data/IN-WM/external/le-wm'
sys.path.insert(0,repo)
import torch, hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
import stable_worldmodel as swm
import stable_pretraining as spt
from train import lejepa_forward
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor

root='/autodl-fs/data/data/IN-WM'
h5=root+'/lewm_storage/datasets/pusht_expert_train.h5'
with initialize_config_dir(version_base=None, config_dir=repo+'/config/train'):
    cfg=compose(config_name='lewm',overrides=['data.dataset.name='+h5])
dcfg=OmegaConf.to_container(cfg.data.dataset,resolve=True)
name=dcfg.pop('name')
ds=swm.data.load_dataset(name,transform=None,**dcfg)
trs=[get_img_preprocessor(source='pixels',target='pixels',img_size=cfg.img_size)]
with open_dict(cfg):
    for col in cfg.data.dataset.keys_to_load:
        if not col.startswith('pixels'): trs.append(get_column_normalizer(ds,col,col))
    cfg.model.action_encoder.input_dim=ds.frameskip*ds.get_dim('action')
ds.transform=spt.data.transforms.Compose(*trs)
batch=next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[0,500000,1000000,1500000]),batch_size=4)))
batch={k:(v.cuda() if torch.is_tensor(v) else v) for k,v in batch.items()}
model=hydra.utils.instantiate(cfg.model).cuda().train()
ckpt=torch.load('/root/.cache/stable-pretraining/runs/20261130/122902/2387627e566d/checkpoints/epoch=0-step=100.ckpt',map_location='cpu',weights_only=True)
model.load_state_dict({k[6:]:v for k,v in ckpt['state_dict'].items() if k.startswith('model.')},strict=True)
class Wrap:
    def __init__(self): self.model=model; self.sigreg=SIGReg(**cfg.loss.sigreg.kwargs).cuda()
    def log_dict(self,*a,**kw): pass
torch.manual_seed(3072); torch.cuda.manual_seed_all(3072)
out=lejepa_forward(Wrap(),batch,'train',cfg)
out['loss'].backward()
encoder=[p for p in model.encoder.parameters() if p.requires_grad]
result={'checkpoint_global_step':ckpt['global_step'],'batch_size':4,'precision':'fp32 diagnostic',
        'loss':float(out['loss'].detach()),'pred_loss':float(out['pred_loss'].detach()),
        'sigreg_loss':float(out['sigreg_loss'].detach()),
        'encoder_trainable_tensors':len(encoder),
        'encoder_tensors_with_gradient':sum(p.grad is not None for p in encoder),
        'encoder_tensors_nonzero_gradient':sum(p.grad is not None and torch.count_nonzero(p.grad).item()>0 for p in encoder),
        'loss_and_gradients_finite':all(torch.isfinite(out[k]).all().item() for k in ('loss','pred_loss','sigreg_loss')) and all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())}
with open(root+'/runs/week3/lewm/trained_probe.json','w') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
