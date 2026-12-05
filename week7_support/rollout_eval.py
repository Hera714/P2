"""W7 paired five-step reference-action rollout and train/dev-only state probe.

This supplements, rather than replaces, W6's three-history 20-step experiment.
W7 uses native planning's one-frame initialization and 25-control reference.
"""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');sys.path.insert(0,str(ROOT))
os.environ.setdefault('STABLEWM_HOME',str(ROOT/'lewm_storage'));os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import torch
from week6_rollout.extract import Dino,LeWM,features
from week6_rollout.analyze import labels,physical_errors

class W7Dino(Dino):
    def __init__(self,label,device='cuda'):
        self.device=device;sys.path.insert(0,str(ROOT/'external/dino_wm'))
        import plan
        from datasets.img_transforms import default_transform
        from datasets.pusht_dset import ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD
        from omegaconf import OmegaConf
        from src.adapters.dino import ModelAdapter
        folder=ROOT/'runs/week7/model_registry/outputs'/label
        cfg=OmegaConf.load(folder/'hydra.yaml');self.original=OmegaConf.to_yaml(cfg);cfg.has_decoder=False
        self.path=folder/'checkpoints'/('model_best.pth' if label=='trained' else 'model_latest.pth')
        self.model=plan.load_model(self.path,cfg,cfg.num_action_repeat,device);self.model.eval();self.adapter=ModelAdapter(self.model)
        self.transform=default_transform(224);self.am,self.ast=ACTION_MEAN,ACTION_STD;self.pm,self.ps=PROPRIO_MEAN,PROPRIO_STD
def feature(z):
    if 'visual' in z:return features(z)[:,:-z['proprio'].shape[-1]]
    return features(z)
def writecsv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def encoder_sha(model):
    h=hashlib.sha256()
    for k,t in sorted(model.encoder.state_dict().items()):h.update(k.encode());h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(0)
    out=ROOT/'runs/week7/rollout_v1'/a.backend;out.mkdir(parents=True,exist_ok=True)
    probes=json.loads((ROOT/'splits/w7_probe_v1.json').read_text())['cases']
    cases=json.loads((ROOT/'splits/w7_formal_tasks.json').read_text())['cases']
    models=['official','trained','cov30','cov100'] if a.backend=='dino' else ['official','trained']
    shared=None
    for label in models:
        dest=out/label;dest.mkdir(exist_ok=True)
        # DINO shared probe is reconstructed from official train/dev encodings
        # on a resumed invocation as well, so no test-derived fitting is possible.
        if (dest/'COMPLETE').exists() and not (a.backend=='dino' and label=='official'):continue
        m=W7Dino(label) if a.backend=='dino' else LeWM(label)
        batches={'probe_train':[],'probe_dev':[]};states={k:[] for k in batches};sums={};squares={};counts={}
        digest=encoder_sha(m.model) if a.backend=='dino' else None
        for i,c in enumerate(probes,1):
            with np.load(c['path']) as z,torch.inference_mode():
                truth=m.encode(m.obs(z));batches[c['role']].append(feature(truth));states[c['role']].append(z['state'])
                if c['role']=='probe_train':
                    for k,v in truth.items():
                        v=v.double().reshape(-1,v.shape[-1]);sums[k]=sums.get(k,0)+v.sum(0).cpu().numpy();squares[k]=squares.get(k,0)+(v*v).sum(0).cpu().numpy();counts[k]=counts.get(k,0)+len(v)
        x,dx=[np.concatenate(batches[k]) for k in ['probe_train','probe_dev']]
        trainstate,devstate=[np.concatenate(states[k]) for k in ['probe_train','probe_dev']]
        y,dy=labels(trainstate),labels(devstate);selection=[]
        if a.backend=='dino' and shared is not None:
            assert shared['encoder_sha']==digest,'Shared visual probe requires exactly identical frozen encoder'
            xm,xs,ym,ys,w,alpha=[shared[k] for k in ['xm','xs','ym','ys','w','alpha']]
            selection=shared['selection']
        else:
            xm=x.mean(0);xs=np.maximum(x.std(0),1e-3);ym=y.mean(0);ys=np.maximum(y.std(0),1e-3)
            xx=(x-xm)/xs;dd=(dx-xm)/xs;gram=xx@xx.T/xx.shape[1];best=None
            for alpha in [.01,1.,100.]:
                w=xx.T@np.linalg.solve(gram+alpha*np.eye(len(xx)),(y-ym)/ys)/xx.shape[1]
                score=float(np.mean((dd@w-(dy-ym)/ys)**2));selection.append(dict(alpha=alpha,dev_standardized_mse=score))
                if best is None or score<best[0]:best=(score,alpha,w)
            _,alpha,w=best
            if a.backend=='dino':shared=dict(xm=xm,xs=xs,ym=ym,ys=ys,w=w,alpha=alpha,selection=selection,encoder_sha=digest)
        np.savez_compressed(dest/'probe.npz',xm=xm,xs=xs,ym=ym,ys=ys,w=w)
        selection_record=dict(alpha=alpha,candidates=selection,train_groups=64,dev_groups=20,train_frames=len(x),dev_frames=len(dx),
            test_used_for_fitting=False,feature='shared frozen visual-only 4x4 pooling' if a.backend=='dino' else 'native CLS embedding',
            encoder_sha=digest,real_dev_errors={k:float(v.mean()) for k,v in physical_errors(((dx-xm)/xs)@w*ys+ym,devstate).items()},
            limitation='Probe error is part of decoded physical error; predicted-latent distribution may be outside fitting support. Not a privileged planning input.')
        (dest/'probe_selection.json').write_text(json.dumps(selection_record,indent=2)+'\n')
        norms={k:np.maximum(np.sqrt(np.maximum(squares[k]/counts[k]-(sums[k]/counts[k])**2,0)),1e-3) for k in sums}
        rows=[]
        for i,c in enumerate(cases,1):
            for side in ['id','ood']:
                with np.load(c['input_path']) as z,torch.inference_mode():
                    raw=dict(pixels=z['pixels_'+side][::5],state=z['states_'+side][::5])
                    obs=m.obs(raw);truth=m.encode(obs)
                    act=((torch.from_numpy(z['reference_actions']).float()-m.am)/m.ast).reshape(1,5,10).cuda()
                    if a.backend=='dino':pred=m.adapter.predict_rollout({k:v[:,:1] for k,v in obs.items()},act)[0]
                    else:
                        r=m.adapter.predict_rollout({'pixels':obs['pixels'][:,:1].unsqueeze(1)},act.unsqueeze(1),history_size=3)
                        pred={'embedding':r['predicted_emb'][:,0]}
                    assert all(v.shape[1]==6 for v in pred.values()),'Expected initial encoding plus five predictions'
                    for k in truth:
                        error=(pred[k][:,1:]-truth[k][:,1:]).square()[0].cpu().numpy()
                        rawerr=error.reshape(5,-1).mean(1);std=(error/(norms[k]**2)).reshape(5,-1).mean(1)
                        for h in [1,5]:rows.append(dict(backend=a.backend,model=label,case_id=c['case_id'],source_group=c['source_group'],condition=side,horizon=h,control_steps=h*5,mode='free',metric='latent_'+k,raw_mse=float(rawerr[h-1]),value=float(std[h-1]),scope='within representation standardized latent error'))
                    for mode,zfeat in [('real_encoding',truth),('free',pred)]:
                        physical=((feature(zfeat)[1:]-xm)/xs)@w*ys+ym
                        for metric,values in physical_errors(physical,raw['state'][1:]).items():
                            for h in [1,5]:rows.append(dict(backend=a.backend,model=label,case_id=c['case_id'],source_group=c['source_group'],condition=side,horizon=h,control_steps=h*5,mode=mode,metric=metric,raw_mse=None,value=float(values[h-1]),scope='probe-derived; paired real encoding baseline required'))
            if i%10==0:print('W7_REFERENCE_ROLLOUT',a.backend,label,i,len(cases),flush=True)
        writecsv(dest/'metrics.csv',rows)
        (dest/'protocol.json').write_text(json.dumps(dict(history=1,horizons=[1,5],control_steps=[5,25],fixed_reference_actions=True,
            native_feedback=True,weight_path=str(m.path),decoder_called=False,
            scope='reference actions on matched ID/OOD; not closed-loop executed-action prediction, not W6 history3/horizon20'),indent=2)+'\n')
        (dest/'COMPLETE').write_text('W7 reference rollout and train/dev probe complete\n')
        del m;torch.cuda.empty_cache()
    print('W7_ROLLOUT_COMPLETE',a.backend,flush=True)
if __name__=='__main__':main()
