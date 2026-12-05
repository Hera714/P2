"""Generate paired legal tasks by physical translation, without model outcomes."""
import argparse,hashlib,json,os,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/autodl-fs/data/data/IN-WM')
sys.path.insert(0,str(ROOT/'external/dino_wm'))
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
from env.pusht.pusht_wrapper import PushTWrapper

def dump(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
def cyclic(a,b):return abs(np.arctan2(np.sin(a-b),np.cos(a-b)))
def legal(env):
    xy=np.asarray(env.agent.position)
    if np.any(xy-15<10) or np.any(xy+15>502):return False
    for shape in env.block.shapes:
        vertices=np.array([env.block.local_to_world(v) for v in shape.get_vertices()])
        if np.any(vertices<10) or np.any(vertices>502):return False
    return True

def replay(env,seed,state,actions):
    first,s=env.prepare(seed,state)
    if not legal(env):return None
    # Small native contact penetration tolerance; no deeply overlapping starts.
    if min(shape.point_query(env.agent.position).distance for shape in env.block.shapes)<14:return None
    pixels=[first['visual']];states=[s]
    for action in actions:
        obs,_,_,info=env.step(action)
        if not legal(env):return None
        pixels.append(obs['visual']);states.append(info['state'])
    return dict(pixels=np.asarray(pixels,dtype=np.uint8),states=np.asarray(states))

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','formal'],required=True);a=p.parse_args()
    spec=json.loads((ROOT/'splits/coverage_30_100_v1.json').read_text())
    protocol=json.loads((ROOT/'configs/ood/w7_protocol_draft.json').read_text())
    target=ROOT/'splits'/f'w7_{a.split}_tasks.json'
    if target.exists():print('Already generated:',target);return
    data=ROOT/'data/pusht_noise/train'
    states=torch.load(data/'states.pth',map_location='cpu').numpy()
    velocity=torch.load(data/'velocities.pth',map_location='cpu').numpy()
    actions=torch.load(data/'rel_actions.pth',map_location='cpu').numpy()/100
    import pickle
    lengths=pickle.load(open(data/'seq_lengths.pkl','rb'))
    ref=np.array([states[spec['groups'][g]['episodes'][0],0] for g in spec['roles']['train']])
    yrange=np.quantile(ref[:,3],[.25,.75]).tolist()
    rng=np.random.default_rng(spec['seed']+(0 if a.split=='dev' else 100000))
    env=PushTWrapper(with_velocity=True,with_target=True)
    out=ROOT/'runs/week7/task_inputs'/a.split;out.mkdir(parents=True,exist_ok=True)
    cases=[];reject=Counter();failgroups=[]
    try:
        for group_index,gid in enumerate(spec['roles'][a.split]):
            eps=spec['groups'][gid]['episodes'];candidates=[]
            for ep in eps:
                n=int(lengths[ep])-25
                if n<=0:continue
                delta=np.linalg.norm(states[ep,25:25+n,2:4]-states[ep,:n,2:4],axis=-1)
                angle=np.abs(np.arctan2(np.sin(states[ep,25:25+n,4]-states[ep,:n,4]),np.cos(states[ep,25:25+n,4]-states[ep,:n,4])))
                candidates.extend((ep,int(o)) for o in np.flatnonzero((delta>=25)|(angle>=np.deg2rad(25))))
            rng.shuffle(candidates);accepted=0;seen=set()
            for attempt,(ep,offset) in enumerate(candidates[:1200]):
                if accepted>=2:break
                # Try both predeclared tails when one direction would hit a wall.
                # Choice uses geometry only, never a model's success or error.
                direction='left' if (group_index+accepted+attempt)%2==0 else 'right'
                oodx=float(rng.uniform(*protocol[f'ood_{direction}_interval']))
                idx=float(rng.uniform(*protocol['id_interval']));y=float(rng.uniform(*yrange))
                init=np.concatenate([states[ep,offset],velocity[ep,offset]]).astype(float)
                id_shift=np.array([idx-init[2],y-init[3]])
                initial_id=init.copy();initial_id[:2]+=id_shift;initial_id[2:4]+=id_shift
                shift=oodx-idx;initial_ood=initial_id.copy();initial_ood[[0,2]]+=shift
                seed=spec['seed']+group_index*100+accepted+(0 if a.split=='dev' else 100000)
                reference=actions[ep,offset:offset+25]
                d=replay(env,seed,initial_id,reference)
                if d is None:reject['id_illegal_geometry_or_initial_penetration']+=1;continue
                o=replay(env,seed,initial_ood,reference)
                if o is None:reject['ood_illegal_geometry_or_initial_penetration']+=1;continue
                expected=d['states'].copy();expected[:,[0,2]]+=shift
                errors=np.abs(expected-o['states']);errors[:,4]=np.abs(np.arctan2(np.sin(expected[:,4]-o['states'][:,4]),np.cos(expected[:,4]-o['states'][:,4])))
                if errors.max()>1e-3:reject['reference_not_translation_equivalent']+=1;continue
                motion=float(np.linalg.norm(d['states'][-1,2:4]-d['states'][0,2:4]))
                angle=float(cyclic(d['states'][-1,4],d['states'][0,4])*180/np.pi)
                if motion<25 and angle<25:reject['insufficient_actual_object_goal_motion']+=1;continue
                if np.linalg.norm(d['states'][-1,:4]-d['states'][0,:4])<20 and angle<20:
                    reject['initial_already_successful']+=1;continue
                if (ep,offset) in seen:reject['duplicate_window']+=1;continue
                seen.add((ep,offset))
                cid=f'{a.split}_{group_index:03d}_{accepted}'
                file=out/(cid+'.npz')
                np.savez_compressed(file,pixels_id=d['pixels'],states_id=d['states'],pixels_ood=o['pixels'],states_ood=o['states'],
                    requested_id=initial_id,requested_ood=initial_ood,reference_actions=reference)
                cases.append(dict(case_id=cid,pair_id=cid,source_group=gid,source_episode=ep,source_offset=offset,
                    environment_seed=seed,planner_seed=seed+1000000,noise_seed=seed+2000000,
                    input_path=str(file),input_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    id_initial=d['states'][0].tolist(),ood_initial=o['states'][0].tolist(),
                    id_goal=d['states'][-1].tolist(),ood_goal=o['states'][-1].tolist(),translation_x=shift,
                    direction=direction,reference_control_steps=25,object_goal_translation=motion,object_goal_angle_deg=angle,
                    reference_translation_max_error=float(errors.max()),selection='geometry, reference motion and exact paired dynamics only; no model outcome'))
                accepted+=1
            if accepted<2:failgroups.append(dict(group=gid,accepted=accepted,candidate_windows=len(candidates)))
            dump(ROOT/'reports/week7'/f'generation_{a.split}_progress.json',dict(groups_done=group_index+1,cases=len(cases),rejections=reject,failed_groups=failgroups))
            print(f'{a.split} group [{group_index+1}/{len(spec["roles"][a.split])}] accepted={accepted}/2',flush=True)
    finally:env.close()
    report=dict(split=a.split,cases=cases,source_groups=len(set(c['source_group'] for c in cases)),
        reference_y_interval=yrange,reference_frames=26,rejections=dict(reject),incomplete_groups=failgroups,
        outcome_blind=True,formal_model_outputs_inspected=False,
        scope='Pure x translation between ID/OOD; shared y placement, orientation, relative pose and true reference controls matched. Initial-support tail shift, not globally unseen region.')
    report['direction_selection']='Alternate predeclared left/right tail attempts; accept by geometry/reference equivalence only; no required per-source direction quota.'
    if failgroups:
        dump(ROOT/'reports/week7'/f'generation_{a.split}_incomplete.json',report)
        raise RuntimeError('Source groups not complete; retain audit, do not silently replace or downsize')
    dump(target,report)
    print('TASK_GENERATION_COMPLETE',a.split,len(cases),'paired tasks',flush=True)

if __name__=='__main__':main()
