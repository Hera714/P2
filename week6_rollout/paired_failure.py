"""Two weight versions predict the SAME saved action sequence on selected W5 cases."""
import argparse,json
import numpy as np
import torch
from extract import ROOT,Dino,LeWM

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True);a=p.parse_args()
    replay=ROOT/'runs/week6_rollout/replay'/a.backend
    rows=json.loads((replay/'audit.json').read_text());pairs={}
    for row in rows:pairs.setdefault(row['case_id'],{})[row['model']]=row
    categories={}
    for cid,g in sorted(pairs.items()):
        key=f'official{int(g["official"]["success"])}_trained{int(g["trained"]["success"])}'
        source='official' if not g['official']['success'] or g['trained']['success'] else 'trained'
        categories.setdefault(key,dict(case_id=cid,source_model=source,category=key))
    out=ROOT/'reports/week6';result=[];torch.set_num_threads(1)
    for label in ['official','trained']:
        adapter=(Dino if a.backend=='dino' else LeWM)(label)
        for c in categories.values():
            source=pairs[c['case_id']][c['source_model']]
            assert source['replay_match']
            with np.load(replay/f'{c["source_model"]}_{c["case_id"]}.npz') as z:
                h=len(z['action'])//5;idx=np.arange(h+1)*5
                obs=adapter.obs({'pixels':z['pixels'][idx],'state':z['state'][idx]})
                act=((torch.from_numpy(z['action'][:h*5]).float()-adapter.am)/adapter.ast).reshape(1,h,10).cuda()
                with torch.inference_mode():
                    true=adapter.encode(obs)
                    if a.backend=='dino':pred=adapter.model.rollout({k:v[:,:1] for k,v in obs.items()},act)[0]
                    else:pred={'embedding':adapter.model.rollout({'pixels':obs['pixels'][:,:1].unsqueeze(1)},act.unsqueeze(1),history_size=3)['predicted_emb'][:,0]}
                    key='visual' if a.backend=='dino' else 'embedding'
                    error=(pred[key][:,1:]-true[key][:,1:]).square().flatten(2).mean(2)[0].cpu().numpy()
                    change=(true[key][:,1:]-true[key][:,:1]).square().flatten(2).mean(2)[0].cpu().numpy()
            result.append(dict(c,backend=a.backend,predicting_model=label,horizon=h,mse_curve=error.tolist(),
                hold_initial_curve=change.tolist(),mean_mse=float(error.mean()),source_success=source['success'],
                interpretation='Fixed actual actions; prediction residual is established, exclusive planning-failure cause is not.'))
        del adapter;torch.cuda.empty_cache()
    (out/f'{a.backend}_paired_fixed_actions.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
