"""Outcome-stratified, lexicographic W7 diagnostics; never replace formal tasks.

Known reference controls are post-hoc diagnostic candidates, never fed to CEM.
Terminal residual frequencies are separate from this selected diagnostic sample.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');sys.path.insert(0,str(ROOT))
os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import torch
from week7_support.rollout_eval import W7Dino,LeWM

RULE=dict(version=1,selection='For each weight, lexicographically first pair in each observed ID/OOD success combination (00,01,10,11); include both ID and OOD rows. Also first official/trained outcome combination within each condition, including perturbations. Deduplicate selected rows. Missing combinations explicitly absent.',
    use='descriptive diagnostic sample only, no population mechanism proportions',
    comparison='same initial observation and fixed actual executed controls; equal25-control candidate ranking only when25 selected commands available',
    reference='pre-frozen true reference commands; execution-noise replay uses same independent noise seed; reference feasibility checked, never assumed',
    thresholds='native task position<20 and angle<20deg; replay max absolute state tolerance0.001; ranking numerical tie tolerance1e-8',
    attribution='known candidate gap is not global CEM suboptimality, local ranking reversal is not sole episode cause; execution noise is not pure forward-model error')

def physical(s,g):
    pos=float(np.linalg.norm(s[:4]-g[:4]));angle=float(abs(np.arctan2(np.sin(s[4]-g[4]),np.cos(s[4]-g[4])))*180/np.pi)
    return dict(joint_position_error=pos,angle_error_deg=angle,success=bool(pos<20 and angle<20))
def recolor(m,obs,condition,protocol,backend):
    if condition!='appearance':return obs
    obs=dict(obs);key='visual' if backend=='dino' else 'pixels';x=obs[key];shape=[1]*x.ndim;shape[-3]=3
    gain=x.new_tensor([protocol['appearance_red_blue_gain'],1.,protocol['appearance_red_blue_gain']]).reshape(shape)
    if backend=='dino':obs[key]=(x+1)*gain-1
    else:
        mean=x.new_tensor([.485,.456,.406]).reshape(shape);std=x.new_tensor([.229,.224,.225]).reshape(shape)
        obs[key]=((x*std+mean)*gain-mean)/std
    return obs
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True)
    p.add_argument('--input',type=Path);p.add_argument('--output',type=Path);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args();torch.set_num_threads(1)
    base=a.input or ROOT/f'runs/week7/{a.backend}/formal_v1';assert (base/'COMPLETE').exists()
    rows=[json.loads(s) for s in (base/'episodes.jsonl').read_text().splitlines()]
    protocol=json.loads((ROOT/'configs/ood/w7_protocol_v1.json').read_text())
    registry=json.loads((ROOT/'configs/ood/w7_diagnostic_selection_v1.json').read_text());assert registry==RULE
    out=a.output or ROOT/'runs/week7/diagnostics_v1'/a.backend;out.mkdir(parents=True,exist_ok=True)
    if a.input is not None:assert a.output is not None,'Preflight/custom inputs require a separate explicit output'
    if (out/'COMPLETE').exists():print('Already complete',out);return
    paired={};selected={};categories=[]
    for r in rows:paired.setdefault((r['model'],r['pair_id']),{})[r['condition']]=r
    for model in sorted(set(r['model'] for r in rows)):
        seen=set()
        for (label,cid),g in sorted(paired.items()):
            if label!=model or not {'id','ood'}<=g.keys():continue
            key=(g['id']['success'],g['ood']['success'])
            if key in seen:continue
            seen.add(key);categories.append(dict(model=model,category='id'+str(int(key[0]))+'_ood'+str(int(key[1])),pair_id=cid))
            for condition in ['id','ood']:selected[(model,condition,cid)]=g[condition]
    for condition in ['id','ood','appearance','execution']:
        old={}
        for r in rows:
            if r['condition']==condition and r['model'].endswith(('official','trained')):old.setdefault(r['pair_id'],{})[r['model'].split('_')[-1]]=r
        seen=set()
        for cid,g in sorted(old.items()):
            if set(g)!={'official','trained'}:continue
            key=(g['official']['success'],g['trained']['success'])
            if key in seen:continue
            seen.add(key)
            for r in g.values():selected[(r['model'],condition,cid)]=r
    (out/'selected.json').write_text(json.dumps(dict(rule=RULE,categories=categories,
        source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        formal_or_preflight='preflight' if a.input else 'formal',
        reset_contract='LeWM reads actual packed HDF5 state dtype; DINO reads original requested NPZ state',
        cases=[dict(model=k[0],condition=k[1],case_id=k[2]) for k in sorted(selected)]),indent=2)+'\n')
    if a.backend=='dino':
        sys.path.insert(0,str(ROOT/'external/dino_wm'));from env.pusht.pusht_wrapper import PushTWrapper
        env=PushTWrapper(with_velocity=True,with_target=True)
    else:
        import stable_worldmodel,gymnasium as gym
        env=gym.make('swm/PushT-v1',render_mode='rgb_array').unwrapped
    def replay(r,initial,goal,actions):
        if a.backend=='dino':obs,s=env.prepare(r['environment_seed'],initial);pixels=[obs['visual']];states=[s]
        else:
            env.reset(seed=r['environment_seed']);env._set_state(initial);env._set_goal_state(goal)
            pixels=[env.render()];states=[env._get_obs()]
        for action in actions:
            value=env.step(action)
            if a.backend=='dino':pixels.append(value[0]['visual']);states.append(value[3]['state'])
            else:pixels.append(env.render());states.append(env._get_obs())
        return np.asarray(pixels,dtype='uint8'),np.asarray(states)
    results=[]
    try:
        for label in sorted(set(k[0] for k in selected)):
            short=label.replace(a.backend+'_','');m=W7Dino(short,a.device) if a.backend=='dino' else LeWM(short,a.device)
            if a.backend=='dino':
                from planning.objectives import create_objective_fn
                objective=create_objective_fn(alpha=1,base=2,mode='last')
            for key,r in sorted(selected.items()):
                if key[0]!=label:continue
                folder=Path(r.get('artifact_dir',base/short/r['condition']/r['case_id']))
                if a.backend=='lewm' and not (folder/'trajectory.npz').exists():
                    matches=[d/short/r['case_id'] for d in [base/r['condition'],*sorted(base.glob(r['condition']+'_retry*'))] if (d/'COMPLETE').exists()]
                    assert matches,'Missing completed case';folder=matches[-1]
                with np.load(folder/'trajectory.npz') as z:
                    states=z['states'].reshape(-1,7);actual=z['environment_actions'].reshape(-1,2)[:r['steps']]
                    commands=z['commanded_actions'].reshape(-1,2)[:r['steps']]
                side='ood' if r['condition']=='ood' else 'id'
                with np.load(r['input_path']) as z:
                    initial=z['requested_'+side].copy();goal=np.asarray(r['goal_state']);goalpixels=z['pixels_'+side][-1:];reference=z['reference_actions'].copy()
                if a.backend=='lewm':
                    # The packed HDF5 state array inherits measured DINO float32.
                    # Reproduce its actual reset request; do not replay the
                    # higher-precision pre-packing request from the NPZ.
                    import h5py
                    partition='dev' if a.input else 'formal'
                    manifest=json.loads((ROOT/f'splits/w7_lewm_{partition}_{r["condition"]}.json').read_text())
                    with h5py.File(manifest['dataset']) as f:
                        initial=f['state'][int(f['ep_offset'][r['episode_id']])]
                pixels,replayed=replay(r,initial,goal,actual)
                error=np.abs(replayed-states[:len(replayed)]);error[:,4]=np.abs(np.arctan2(np.sin(replayed[:,4]-states[:len(replayed),4]),np.cos(replayed[:,4]-states[:len(replayed),4])))
                replay_error=float(error.max());assert replay_error<1e-3,('Replay mismatch; no attribution',key,replay_error)
                h=min(15,len(actual)//5)
                if h==0:
                    # Native success may occur before five controls. Preserve
                    # the case and replay audit, but invent no full model step.
                    record=dict(backend=a.backend,model=label,condition=r['condition'],case_id=r['case_id'],source_group=r['source_group'],episode_success=r['success'],
                        replay_max_abs_error=replay_error,actual_action_horizon=0,latent_error={},candidate_horizon=None,candidates=None,
                        diagnosis='selected_execution_shorter_than_one_model_step; prediction_and_ranking_not_assessed',
                        limitation='Valid native short episode; fewer than5 actual controls. Included in selection and success statistics, no invented horizon.')
                    results.append(record);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                    np.savez_compressed(out/f'{short}_{r["condition"]}_{r["case_id"]}.npz',state=replayed,actions=actual,goal=goal)
                    print('W7_DIAGNOSTIC_SHORT_VALID',a.backend,label,r['condition'],r['case_id'],len(actual),flush=True)
                    continue
                indexes=np.arange(h+1)*5
                def obs(p,s):return recolor(m,m.obs(dict(pixels=p,state=s)),r['condition'],protocol,a.backend)
                def predict(observation,actions):
                    act=((torch.from_numpy(actions).float()-m.am)/m.ast).reshape(1,len(actions)//5,10).to(a.device)
                    if a.backend=='dino':return m.model.rollout({k:v[:,:1] for k,v in observation.items()},act)[0]
                    return {'embedding':m.model.rollout({'pixels':observation['pixels'][:,:1].unsqueeze(1)},act.unsqueeze(1),history_size=3)['predicted_emb'][:,0]}
                with torch.inference_mode():
                    observation=obs(pixels[indexes],replayed[indexes]);truth=m.encode(observation);pred=predict(observation,actual[:h*5])
                    latent={k:((pred[k][:,1:]-truth[k][:,1:]).square().flatten(2).mean(2)[0].cpu().numpy()).tolist() for k in truth}
                    values=None;diagnosis='selected_execution_shorter_than25; ranking_not_assessed'
                    if len(commands)>=25:
                        target=m.encode(obs(goalpixels,goal[None]));start=obs(pixels[:1],replayed[:1])
                        def cost(z):
                            if a.backend=='dino':return float(objective(z,target)[0])
                            return float((z['embedding'][:,-1:]-target['embedding']).square().sum(-1).mean())
                        values={}
                        for candidate,cmd in [('selected',commands[:25]),('reference',reference)]:
                            executed=cmd.copy()
                            if r['condition']=='execution':executed=executed+np.random.default_rng(r['noise_seed']).uniform(-protocol['execution_uniform_amplitude'],protocol['execution_uniform_amplitude'],cmd.shape)
                            cp,cs=replay(r,initial,goal,executed)
                            values[candidate]=dict(predicted_native_cost=cost(predict(start,cmd)),realized_native_cost=cost(m.encode(obs(cp[-1:],cs[-1:]))),physical=physical(cs[-1],goal))
                        s,t=values['selected'],values['reference']
                        if s['physical']['success'] and t['physical']['success']:diagnosis='both_candidates_feasible; cost_difference_not_failure_evidence'
                        elif not t['physical']['success']:diagnosis='reference_not_feasible_under_this_condition; no_search_attribution'
                        elif t['predicted_native_cost']+1e-8<s['predicted_native_cost']:diagnosis='known_feasible_candidate_predicted_better; local_search_gap'
                        elif t['realized_native_cost']+1e-8<s['realized_native_cost']:diagnosis='execution_mismatch_or_model_ranking_error' if r['condition']=='execution' else 'predicted_ranking_reverses_realized_ranking; model_cost_ranking_error'
                        else:diagnosis='goal_latent_cost_and_physical_feasibility_mismatch_or_tie; uncertain'
                record=dict(backend=a.backend,model=label,condition=r['condition'],case_id=r['case_id'],source_group=r['source_group'],episode_success=r['success'],
                    replay_max_abs_error=replay_error,actual_action_horizon=h,latent_error=latent,
                    candidate_horizon=5 if values else None,candidates=values,diagnosis=diagnosis,
                    limitation='Selected diagnostic sample and first MPC block only; not a population mechanism fraction, exclusive full-episode cause, or proof of global CEM optimality.')
                results.append(record);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                np.savez_compressed(out/f'{short}_{r["condition"]}_{r["case_id"]}.npz',state=replayed,actions=actual,goal=goal,**{'mse_'+k:np.array(v) for k,v in latent.items()})
                print('W7_DIAGNOSTIC',a.backend,label,r['condition'],r['case_id'],diagnosis,flush=True)
            del m;torch.cuda.empty_cache()
    finally:env.close()
    (out/'COMPLETE').write_text('Outcome-stratified replay and native-cost diagnostic complete\n')
if __name__=='__main__':main()
