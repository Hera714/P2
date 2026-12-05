"""Freeze grouped source partitions before training or formal planner outcomes."""
import hashlib,json,pickle,random
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/autodl-fs/data/data/IN-WM')
SEED=20261207

def frozen(path,obj):
    text=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
    if path.exists() and path.read_text()!=text:raise RuntimeError('Frozen file differs: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)

def main():
    state=torch.load(ROOT/'data/pusht_noise/train/states.pth',map_location='cpu').numpy()
    lengths=pickle.load(open(ROOT/'data/pusht_noise/train/seq_lengths.pkl','rb'))
    groups={}
    for ep,s in enumerate(state):
        pose=','.join(map(str,np.round(s[0,2:5],3)))
        gid=hashlib.sha256(pose.encode()).hexdigest()[:16]
        groups.setdefault(gid,dict(initial_object_pose=list(map(float,s[0,2:5])),episodes=[]))['episodes'].append(ep)
    keys=sorted(groups);random.Random(SEED).shuffle(keys)
    assert len(keys)==185
    roles=dict(dev=keys[:20],formal=keys[20:50],train=keys[50:])
    trainkeys=list(roles['train']);random.Random(SEED+1).shuffle(trainkeys)
    subset=trainkeys[:round(.30*len(trainkeys))]
    geteps=lambda gs:sorted(ep for g in gs for ep in groups[g]['episodes'])
    train100=geteps(roles['train']);train30=geteps(subset);dev=geteps(roles['dev']);formal=geteps(roles['formal'])
    assert set(train30)<=set(train100) and not set(train100)&set(dev+formal)
    reference=state[[groups[g]['episodes'][0] for g in roles['train']],0]
    q=np.quantile(reference[:,2],[.05,.25,.5,.75,.95])
    spec=dict(schema_version=1,seed=SEED,source='pusht_noise/train',groups=groups,roles=roles,
        coverage30_groups=subset,train100_episodes=train100,train30_episodes=train30,dev_episodes=dev,formal_episodes=formal,
        actual_episode_fraction=len(train30)/len(train100),actual_group_fraction=len(subset)/len(roles['train']),
        group_proxy='initial object x/y/angle rounded0.001; all101 replicas stay together; not proven original demonstration lineage',
        pool_definition='100% = all135 permitted training configuration groups after20dev/30formal source groups held out; not all original data',
        world_model_budget=dict(updates_per_run=10000,micro_batch=8,gradient_accumulation=4,effective_batch=32,
            initialization_seed=0,validation_every_updates=500,validation_max_batches=20,primary_checkpoint='last at10000',
            note='Native loader writes effective_batch_size8 before custom accumulation; actual W4 training_last.micro_seen/step=4. Corrected metadata, unchanged mechanism.'),
        native_normalization='Fixed original DINO constants reused in both coverage jobs to preserve preprocessing; these historical constants are not re-estimated on eval. Not a strict no-prior-information protocol.',
        dino_versions=['official','w6_best9000','coverage30_last10000','coverage100_last10000'])
    protocol=dict(schema_version=1,protocol_id='w7_initial_x_tail_translation_v1',seed=SEED,
        support_reference='One initial object pose per permitted train100 group; no dev/formal observations used to fit thresholds',
        feature='T object initial x coordinate',train_initial_x_quantiles=dict(zip(['q05','q25','q50','q75','q95'],q.tolist())),
        id_interval=[float(q[1]),float(q[3])],
        ood_left_interval=[max(40.,float(q[0])-30),float(q[0])-10],
        ood_right_interval=[float(q[4])+10,min(470.,float(q[4])+30)],
        definition='Initial-coordinate tail support shift; original full trajectories visited x outside these initial support intervals, so NOT strictly unseen state region.',
        paired_intervention='Translate agent and object in x by same offset; preserve y/angle/velocity, reference action sequence and target generation. Require reference trajectories differ only by translation and avoid boundaries.',
        reference_control_steps=25,goal_object_min_translation=25.,goal_object_min_angle_deg=25.,
        generation_acceptance='Legal geometry throughout reference; initial not already successful; object translation>=25 OR angle change>=25deg; ID/OOD reference state translation error<=0.001. No model success used.',
        dev_groups=20,dev_pairs_per_group=2,formal_groups=30,formal_pairs_per_group=2,
        formal_pairs=60,formal_sampling_reason='60 pairs from30 disjoint source proxies; group CI used; moderate/large effects can be assessed, small effects may remain uncertain. No outcome-driven extension.',
        planner=dict(cem_max_iterations=30,candidates=300,elite=30,mpc_max_iterations=3,model_horizon=5,frameskip=5,
            physical_control_budget=75,simulator_assisted_early_stop=True,unchanged_from_w5=True),
        candidate_perturbations=dict(appearance=dict(type='red_blue_channel_gain',dev_candidate_gains=[.95,.90,.85],
            selection='Choose largest dev gain change keeping object/background distinction; do not choose by formal model decline',formal_apply='same pixel transform on all current/future/goal encoder inputs'),
            execution=dict(type='bounded_uniform_physical_action_addition',dev_candidate_amplitudes=[.01,.02],
            selection='Use dev command/noise and reference feasibility only; independent seed; no search for decline',
            clipping='Noise bounded; preserve native action execution, no new baseline clipping')),
        comparison=dict(main='four DINO versions each ID/OOD',perturbations='official and W6_best9000 on ID+appearance and ID+execution noise; clean ID shared baseline',
            lewm='official and best9500 corresponding ID/OOD and independent appearance/execution conditions; native protocol retained'),
        temporal_scope='control10Hz, physics100Hz; source MP4 encoding30fps is not physical control rate',
        status='source partitions and support thresholds frozen; dev perturbation calibration and engineering smoke pending; formal model outputs not inspected')
    frozen(ROOT/'splits/coverage_30_100_v1.json',spec)
    frozen(ROOT/'configs/ood/w7_protocol_draft.json',protocol)
    summary=dict(groups={k:len(v) for k,v in roles.items()},episodes=dict(train30=len(train30),train100=len(train100),dev=len(dev),formal=len(formal)),
        actual_fraction=spec['actual_episode_fraction'],x_support=protocol['train_initial_x_quantiles'],id_interval=protocol['id_interval'],ood_intervals=[protocol['ood_left_interval'],protocol['ood_right_interval']])
    frozen(ROOT/'reports/week7/split_audit.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
