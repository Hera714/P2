import hashlib, json
import numpy as np
from stable_worldmodel.envs.pusht.env import PushT

path='/autodl-fs/data/data/IN-WM/runs/week3/eval_cases.json'
doc=json.load(open(path))
env=PushT(render_mode='rgb_array')
for case in doc['cases']:
    checks=[]
    options={'state':np.array(case['initial_state']), 'goal_state':np.array(case['goal_state'])}
    for _ in range(2):
        obs, info=env.reset(seed=case['seed'],options=options)
        image=env.render()
        checks.append((obs['state'].copy(),hashlib.sha256(image.tobytes()).hexdigest(),
                       hashlib.sha256(env._goal.tobytes()).hexdigest()))
    assert np.array_equal(checks[0][0],checks[1][0]) and checks[0][1:]==checks[1][1:]
    case['lewm_reset_state']=checks[0][0].tolist()
    case['lewm_initial_visual_sha256']=checks[0][1]
    case['lewm_goal_visual_sha256']=checks[0][2]
    case['cross_simulator_state_max_abs_difference']=float(np.max(np.abs(checks[0][0]-case['reset_initial_state'])))
env.close()
doc['lewm_validation']='PushT.reset(seed=seed, options={state,goal_state}) repeated twice; state and image hashes match across repeats.'
doc['caveat']='Each simulator reproduces the supplied states and goals on repeated reset; cross-simulator image and transition equivalence are not assumed.'
with open(path,'w') as f:json.dump(doc,f,indent=2)
print('LeWM reset verified for',len(doc['cases']),'cases; max state diff', max(c['cross_simulator_state_max_abs_difference'] for c in doc['cases']))
