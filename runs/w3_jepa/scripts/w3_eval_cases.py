import hashlib
import json
import numpy as np
from env.pusht.pusht_wrapper import PushTWrapper

env = PushTWrapper(with_velocity=True, with_target=True)
cases = []
for seed in range(10):
    initial, goal = env.sample_random_init_goal_states(seed)
    checks = []
    for _ in range(2):
        obs, state = env.prepare(seed, initial.copy())
        obs_goal, goal_state = env.prepare(seed, goal.copy())
        checks.append((state.copy(), goal_state.copy(),
                       hashlib.sha256(np.asarray(obs['visual']).tobytes()).hexdigest(),
                       hashlib.sha256(np.asarray(obs_goal['visual']).tobytes()).hexdigest()))
    assert np.array_equal(checks[0][0], checks[1][0]) and np.array_equal(checks[0][1], checks[1][1])
    assert checks[0][2:] == checks[1][2:]
    cases.append({'episode_id': seed, 'seed': seed, 'initial_state': initial.tolist(),
                  'goal_state': goal.tolist(), 'reset_initial_state': checks[0][0].tolist(),
                  'reset_goal_state': checks[0][1].tolist(),
                  'initial_visual_sha256': checks[0][2], 'goal_visual_sha256': checks[0][3]})
env.close()
doc = {'schema_version': 1, 'simulator': 'DINO-WM PushTWrapper',
       'source_commit': '0a9492fa12044b852ae9e001cc74604b79c8bb0c',
       'state_order': ['agent_x', 'agent_y', 'block_x', 'block_y', 'block_angle_rad', 'velocity_x', 'velocity_y'],
       'generation': 'sample_random_init_goal_states(seed); prepare(seed, state); validated two independent resets',
       'caveat': 'Reconstruction validated in DINO-WM simulator only; equivalence in LeWM requires separate verification.',
       'cases': cases}
with open('/autodl-fs/data/data/IN-WM/runs/week3/eval_cases.json', 'w') as f:
    json.dump(doc, f, indent=2)
print('Validated', len(cases), 'cases')
