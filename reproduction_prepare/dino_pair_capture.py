import json
import os
import time
import hydra
import numpy as np
import torch
import plan
from planning.evaluator import PlanEvaluator
from utils import cfg_to_dict

if os.environ.get('DINO_CASE_IDS'):
    ids = [int(v) for v in os.environ['DINO_CASE_IDS'].split(',')]
    def fixed_segments(self, traj_len):
        if len(ids) != self.n_evals: raise ValueError('DINO_CASE_IDS count mismatch')
        observations, states, actions, infos = [], [], [], []
        for idx in ids:
            obs, act, state, info = self.dset[idx]
            if len(state) < traj_len: raise ValueError(f'Episode {idx} too short')
            observations.append({key: value[:traj_len] for key, value in obs.items()})
            states.append(state[:traj_len].numpy())
            actions.append(act[:self.frameskip*self.goal_H])
            infos.append(info)
        return observations, states, actions, infos
    plan.PlanWorkspace.sample_traj_segment_from_dset = fixed_segments

original_eval = PlanEvaluator.eval_actions
def eval_record(self, actions, action_len=None, filename='output', save_video=False):
    result = original_eval(self, actions, action_len, filename, save_video)
    if filename == 'output_final':
        logs, success, obs, states = result
        state0 = np.asarray(self.state_0)
        goal = np.asarray(self.state_g)
        all_states = np.asarray(states)
        if action_len is None:
            final = all_states[:, -1]
        else:
            lengths = np.asarray(action_len)
            indices = np.where(np.isfinite(lengths), lengths * self.frameskip, -1).astype(int)
            final = all_states[np.arange(len(indices)), indices]
        rows = [{'case_id':i,'dataset_episode_id':(ids[i] if os.environ.get('DINO_CASE_IDS') else None), 'seed':int(self.seed[i]),'initial_state':state0[i].tolist(),
                 'goal_state':goal[i].tolist(),'final_state':final[i].tolist(),
                 'success':bool(success[i])} for i in range(len(success))]
        with open('episode_results.json','w') as f: json.dump(rows,f,indent=2)
    return result
PlanEvaluator.eval_actions = eval_record

original_plan = plan.PlanWorkspace.perform_planning
def timed(self):
    start = time.perf_counter()
    result = original_plan(self)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    with open('timing.json','w') as f:
        json.dump({'planning_and_final_evaluation_seconds':time.perf_counter()-start,
                   'case_count':self.n_evals,'note':'Whole batch wall time; includes evaluator and video overhead, not per-episode latency.'},f,indent=2)
    return result
plan.PlanWorkspace.perform_planning = timed

@hydra.main(version_base=None, config_path='/autodl-fs/data/data/IN-WM/external/dino_wm/conf', config_name='plan_pusht_local')
def main(cfg):
    d=cfg_to_dict(cfg)
    d['saved_folder']=os.getcwd()
    d['wandb_logging']=False
    plan.planning_main(d)

if __name__ == '__main__': main()
