"""Inspect one failed replay via exact World setup; no outcome or threshold tuning."""
import json
from pathlib import Path
import numpy as np
import stable_worldmodel as swm
ROOT=Path('/autodl-fs/data/data/IN-WM')
rows=[json.loads(s) for s in (ROOT/'runs/week7/lewm/formal_v1/episodes.jsonl').read_text().splitlines()]
r=next(r for r in rows if r['model']=='lewm_official' and r['condition']=='id' and r['case_id']=='formal_001_1')
with np.load(Path(r['artifact_dir'])/'trajectory.npz') as z:recorded=z['states'];actions=z['environment_actions'][:r['steps']]
with np.load(r['input_path']) as z:original_request=z['requested_id']
import h5py
with h5py.File(ROOT/'runs/week7/task_inputs/lewm_formal_id.h5') as f:requested=f['state'][int(f['ep_offset'][r['episode_id']])]
world=swm.World(env_name='swm/PushT-v1',num_envs=1,max_episode_steps=150,image_shape=(224,224))
world.reset(seed=r['environment_seed']);env=world.envs.envs[0].unwrapped
env._set_state(requested);env._set_goal_state(np.asarray(r['goal_state']))
states=[env._get_obs()]
for action in actions:env.step(action);states.append(env._get_obs())
states=np.asarray(states);delta=np.abs(states-recorded);delta[:,4]=np.abs(np.arctan2(np.sin(states[:,4]-recorded[:,4]),np.cos(states[:,4]-recorded[:,4])))
idx=np.unravel_index(delta.argmax(),delta.shape)
result=dict(reset_dtype=str(requested.dtype),request_rounding_max=float(np.abs(requested-original_request).max()),max_error=float(delta.max()),index=list(map(int,idx)),replayed=float(states[idx]),recorded=float(recorded[idx]),
    per_column_max=delta.max(0).tolist(),initial_recorded=recorded[0].tolist(),initial_replayed=states[0].tolist(),
    max_abs_recorded=np.abs(recorded).max(0).tolist(),action_abs_max=float(np.abs(actions).max()),
    exact_float32_quantization_match=bool(np.array_equal(states.astype('float32'),recorded.astype('float32'))),
    initial_true_matches=bool(np.allclose(r['initial_state'],states[0],rtol=0,atol=1e-12)))
world.close();(ROOT/'reports/week7/replay_contract_investigation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
