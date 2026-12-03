"""Predict along actual W5 executed actions; never rerun or modify the planner."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from extract import ROOT,Dino,LeWM,features
from analyze import physical_errors

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',required=True,choices=['dino','lewm']);a=p.parse_args()
    src=ROOT/'runs/week6_rollout/replay'/a.backend
    audit=json.loads((src/'audit.json').read_text())
    out=ROOT/'runs/week6_rollout/failure_prediction'/a.backend;out.mkdir(parents=True,exist_ok=True)
    rows=[];torch.set_num_threads(1)
    for label in ['official','trained']:
        adapter=(Dino if a.backend=='dino' else LeWM)(label)
        probe=np.load(ROOT/'reports/week6'/f'{a.backend}_{label}_probe.npz')
        def physical(x):return ((x-probe['xm'])/probe['xs'])@probe['w']*probe['ys']+probe['ym']
        for i,r in enumerate(x for x in audit if x['model']==label):
            if not r['replay_match']:continue
            cid=r['case_id']
            with np.load(src/f'{label}_{cid}.npz') as z:
                # Actual W5 histories begin with one observation, not fabricated 3-frame history.
                h=min(20,len(z['action'])//5)
                if h<1:continue
                indexes=np.arange(h+1)*5
                pack={'pixels':z['pixels'][indexes], 'state':z['state'][indexes]}
                obs=adapter.obs(pack)
                act=((torch.from_numpy(z['action'][:h*5]).float()-adapter.am)/adapter.ast).reshape(1,h,10).cuda()
                with torch.inference_mode():
                    real=adapter.encode(obs)
                    if a.backend=='dino':
                        pred=adapter.model.rollout({k:v[:,:1] for k,v in obs.items()},act)[0]
                        response=adapter.model.rollout({k:v[:,:1] for k,v in obs.items()},torch.zeros_like(act))[0]
                    else:
                        pred={'embedding':adapter.model.rollout({'pixels':obs['pixels'][:,:1].unsqueeze(1)},act.unsqueeze(1),history_size=3)['predicted_emb'][:,0]}
                        response={'embedding':adapter.model.rollout({'pixels':obs['pixels'][:,:1].unsqueeze(1)},torch.zeros_like(act).unsqueeze(1),history_size=3)['predicted_emb'][:,0]}
                    truthfeat=features(real);predfeat=features(pred)
                    pr=physical(predfeat);tr=physical(truthfeat)
                    arrays=dict(state=pack['state'],predicted_physical=pr,encoded_physical=tr,contact=z['contact'],goal=z['goal'])
                    r=dict(r,effective_horizon=h,history=1,
                        input_protocol='W5 actual single-observation initialization; not main three-frame rollout protocol',
                        first_step_visual_error=None)
                    for key in real:
                        truth=real[key][:,1:];free=pred[key][:,1:]
                        error=(free-truth).square().flatten(2).mean(2)[0].cpu().numpy()
                        persistence=(real[key][:,:1].expand_as(truth)-truth).square().flatten(2).mean(2)[0].cpu().numpy()
                        sensitivity=(response[key][:,1:]-free).square().flatten(2).mean(2)[0].cpu().numpy()
                        arrays['mse_'+key]=error;arrays['persistence_mse_'+key]=persistence;arrays['response_mse_'+key]=sensitivity
                        r[key+'_mse_mean']=float(error.mean());r[key+'_mse_final']=float(error[-1])
                        r[key+'_persistence_mse_mean']=float(persistence.mean())
                        r[key+'_action_response_mse_final']=float(sensitivity[-1])
                    for metric,val in physical_errors(pr[1:],pack['state'][1:]).items():r['pred_'+metric+'_final']=float(val[-1])
                    for metric,val in physical_errors(tr[1:],pack['state'][1:]).items():r['encoded_'+metric+'_final']=float(val[-1])
                    np.savez_compressed(out/f'{label}_{cid}.npz',**arrays)
                    rows.append(r);(out/'results.json').write_text(json.dumps(rows,indent=2))
            print(f'{a.backend}/{label} failure diagnostic [{i+1}/20] {cid}',flush=True)
        del adapter;torch.cuda.empty_cache()
    (out/'COMPLETE').write_text('Verified replay diagnostics complete\n')

if __name__=='__main__':main()
