"""Keep W4 native forward/loss/optimizers; change grouped data and bookkeeping."""
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'external/dino_wm'));sys.path.insert(0,str(ROOT/'reproduction_prepare'))
os.environ.setdefault('WANDB_MODE','disabled')
import torch
import hydra
import dino_training as previous
import train as native
from omegaconf import OmegaConf,open_dict

init=native.Trainer.init_models
def init_models(self):
    native.seed(self.cfg.training.seed)
    init(self)
native.Trainer.init_models=init_models

def digest_module(module):
    h=hashlib.sha256()
    for key,t in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def run(self):
    out=Path.cwd();coverage=str(self.cfg.env.dataset.coverage)
    accum=int(os.environ['DINO_ACCUM']);budget=int(os.environ['DINO_MAX_STEPS'])
    assert budget in [5,10000] and accum==4
    with open_dict(self.cfg):
        self.cfg.gradient_accumulation=accum
        self.cfg.micro_batch_size=self.cfg.training.batch_size
        self.cfg.effective_batch_size=self.cfg.training.batch_size*accum
        self.cfg.optimizer_update_budget=budget
        self.cfg.validation_batch_limit=int(os.environ['DINO_VAL_BATCHES'])
        self.cfg.primary_checkpoint='last at the same optimizer update'
    (out/'hydra.yaml').write_text(OmegaConf.to_yaml(self.cfg,resolve=True))
    signature={k:digest_module(getattr(self,k)) for k in ['predictor','proprio_encoder','action_encoder','encoder']}
    if os.environ.get('DINO_RESUME','0')!='1':
        (out/'initialization_sha256.json').write_text(json.dumps(signature,indent=2)+'\n')
        common=ROOT/'runs/week7/coverage_v1/paired_initialization.json'
        if budget==10000:
            if common.exists():assert json.loads(common.read_text())==signature,'Coverage models must start identically'
            else:common.parent.mkdir(parents=True,exist_ok=True);common.write_text(json.dumps(signature,indent=2)+'\n')
    train_windows=len(self.datasets['train']);dev_windows=len(self.datasets['valid'])
    spec=json.loads((ROOT/'splits/coverage_30_100_v1.json').read_text())
    record=dict(coverage=coverage,budget_updates=budget,micro_batch=8,accumulation=4,effective_batch=32,
        total_sample_presentations=budget*32,train_windows=train_windows,dev_windows=dev_windows,
        equivalent_window_epochs=budget*32/train_windows,seed=0,encoder_frozen=True,decoder=False,
        source_episodes=len(spec[f'train{coverage}_episodes']),
        initial_model_sha256=signature,original_forward_loss_optimizers_unchanged=True,
        legacy_metadata_correction='W4 micro_seen40000/step10000 implies accumulation4, effective batch32, not the unadjusted native cfg field8.')
    (out/'training_protocol.json').write_text(json.dumps(record,indent=2)+'\n')
    original_save=torch.save
    def atomic_save(obj,path,*args,**kwargs):
        if isinstance(path,(str,Path)) and Path(path).resolve().is_relative_to(out):
            p=Path(path);tmp=p.with_name(p.name+'.tmp');original_save(obj,tmp,*args,**kwargs);os.replace(tmp,p)
        else:original_save(obj,path,*args,**kwargs)
    torch.save=atomic_save
    begin=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:previous.runner(self)
    finally:
        torch.save=original_save
        record.update(elapsed_seconds=time.perf_counter()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (out/'training_protocol.json').write_text(json.dumps(record,indent=2)+'\n')
    last=torch.load(out/'training_last.pth',map_location='cpu',weights_only=False)
    assert last['step']==budget and last['micro_seen']==budget*accum
    (out/'COMPLETE').write_text(f'Finished {budget} optimizer updates; best/last and loss/config retained\n')

native.Trainer.run=run
@hydra.main(version_base=None,config_path=str(ROOT/'external/dino_wm/conf'),config_name='train')
def main(cfg):native.Trainer(cfg).run()

if __name__=='__main__':main()
