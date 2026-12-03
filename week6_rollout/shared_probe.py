"""One visual-only DINO probe shared across both exactly equal frozen encoders."""
import json
import numpy as np
from analyze import ROOT,labels,physical_errors,savecsv,ci

def main():
    base=ROOT/'runs/week6_rollout/extraction_v1/dino';out=ROOT/'reports/week6'
    cases={k:json.loads((ROOT/'data/manifests/w6'/(k+'.json')).read_text())['cases'] for k in ['probe_train','probe_dev','rollout_eval']}
    def load(role):
        x=[];y=[];s=[]
        for c in cases[role]:
            with np.load(base/'official'/(c['case_id']+'.npz')) as z:
                x.append(z['features'][:,:-10]);y.append(labels(z['state']));s.append(z['state'])
        return np.concatenate(x),np.concatenate(y),np.concatenate(s)
    x,y,_=load('probe_train');dx,dy,ds=load('probe_dev')
    xm=x.mean(0);xs=np.maximum(x.std(0),1e-3);ym=y.mean(0);ys=np.maximum(y.std(0),1e-3)
    x=(x-xm)/xs;dx=(dx-xm)/xs;gram=x@x.T/x.shape[1]
    candidates=[]
    for alpha in [.01,1.,100.]:
        w=x.T@np.linalg.solve(gram+alpha*np.eye(len(x)),(y-ym)/ys)/x.shape[1]
        score=float(np.mean((dx@w-(dy-ym)/ys)**2));candidates.append((score,alpha,w))
    score,alpha,w=min(candidates,key=lambda x:x[0]);rows=[]
    for metric,v in physical_errors(dx@w*ys+ym,ds).items():
        rows.append(dict(model='shared_dino_visual',mode='real_encoding',partition='probe_dev',metric=metric,horizon=0,mean=float(v.mean()),ci_low=None,ci_high=None,windows=len(v),source_episodes=16))
    for model in ['official','trained']:
        detail=[]
        for c in cases['rollout_eval']:
            with np.load(base/model/(c['case_id']+'.npz')) as z:
                for mode,feat in [('real_encoding',z['features'][3:23,:-10]),('free',z['free_features'][:,:-10])]:
                    for metric,v in physical_errors(((feat-xm)/xs)@w*ys+ym,z['state'][3:23]).items():
                        for h in [1,5,10,20]:detail.append((mode,metric,h,c['episode'],float(v[h-1])))
        for mode,metric,h in sorted(set(r[:3] for r in detail)):
            chosen=[r for r in detail if r[:3]==(mode,metric,h)]
            mean,lo,hi=ci([r[4] for r in chosen],[r[3] for r in chosen])
            rows.append(dict(model=model,mode=mode,partition='rollout_eval',metric=metric,horizon=h,mean=mean,ci_low=lo,ci_high=hi,windows=len(chosen),source_episodes=10))
    np.savez_compressed(out/'dino_shared_visual_probe.npz',xm=xm,xs=xs,ym=ym,ys=ys,w=w)
    savecsv(out/'dino_shared_visual_probe_metrics.csv',rows)
    (out/'dino_shared_visual_probe_selection.json').write_text(json.dumps(dict(alpha=alpha,dev_score=score,
        candidates=[dict(alpha=r[1],dev_score=r[0]) for r in candidates],
        justification='Real visual encodings bitwise identical across both versions; one shared visual-only probe. Full visual+proprio probes remain separately identified.'),indent=2))
    print('Shared DINO visual probe completed',flush=True)

if __name__=='__main__':main()
