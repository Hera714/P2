"""W7 frozen tasks with unchanged W5/native MPC, evaluator and CEM mechanisms."""
import os,sys,json
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM')
sys.path[:0]=[str(ROOT/'week5_dino'),str(ROOT),str(ROOT/'external/dino_wm')]
import worker_v2 as w5
import numpy as np
import torch
from env.pusht.pusht_wrapper import PushTWrapper
case=w5.legacy.case
protocol=json.loads((ROOT/'configs/ood/w7_protocol_v1.json').read_text())
native_prepare=PushTWrapper.prepare;native_step=PushTWrapper.step
def prepare(self,*args,**kwargs):
    self._w7_active=False
    result=native_prepare(self,*args,**kwargs)
    self._w7_rng=np.random.default_rng(case['noise_seed']);self._w7_active=True
    return result
def step(self,action):
    if case['condition']=='execution' and getattr(self,'_w7_active',False):
        action=np.asarray(action)+self._w7_rng.uniform(-protocol['execution_uniform_amplitude'],protocol['execution_uniform_amplitude'],np.asarray(action).shape)
    return native_step(self,action)
PushTWrapper.prepare=prepare;PushTWrapper.step=step

def targets(self):
    side='ood' if case['condition']=='ood' else 'id'
    with np.load(case['input_path']) as z:
        state=z['states_'+side]
        self.state_0=z['requested_'+side][None].copy();self.state_g=state[-1:]
        pixels=z['pixels_'+side]
        self.obs_0={'visual':pixels[None,:1], 'proprio':state[None,:1,[0,1,5,6]]}
        self.obs_g={'visual':pixels[None,-1:], 'proprio':state[None,-1:,[0,1,5,6]]}
    # Explicit indexing avoids NumPy advanced-index dimension reordering.
    self.obs_0['proprio']=state[:1][:,[0,1,5,6]][None]
    self.obs_g['proprio']=state[-1:][:,[0,1,5,6]][None]
    self.eval_seed=[case['environment_seed']];self.gt_actions=None
w5.legacy.plan.PlanWorkspace.prepare_targets=targets

encode=w5.ModelAdapter.encode_obs
def color(self,obs):
    if case['condition']=='appearance':
        obs=dict(obs);x=obs['visual'];shape=[1]*x.ndim;shape[-3]=3
        gain=x.new_tensor([protocol['appearance_red_blue_gain'],1.,protocol['appearance_red_blue_gain']]).reshape(shape)
        obs['visual']=(x+1)*gain-1
    return encode(self,obs)
w5.ModelAdapter.encode_obs=color
evaluate=w5.legacy.PlanEvaluator.eval_actions
def record(self,actions,action_len=None,filename='output',save_video=False):
    result=evaluate(self,actions,action_len,filename,save_video)
    if filename=='output_final':
        path=Path('trajectory.npz')
        with np.load(path) as z:arrays=dict(z)
        commands=arrays['environment_actions'].copy();actual=commands.copy()
        if case['condition']=='execution':
            actual+=np.random.default_rng(case['noise_seed']).uniform(-protocol['execution_uniform_amplitude'],protocol['execution_uniform_amplitude'],actual.shape)
        arrays.update(commanded_actions=commands,environment_actions=actual)
        np.savez_compressed(path,**arrays)
        row=json.loads(Path('result.json').read_text());end=np.asarray(row['final_state']);goal=np.asarray(row['goal_state'])
        row.update(w7_protocol=protocol['protocol_id'],condition=case['condition'],task_pair_id=case['pair_id'],
            actual_initial_state=arrays['states'][0,0].tolist(),
            object_position_error=float(np.linalg.norm(end[2:4]-goal[2:4])),
            pusher_position_error=float(np.linalg.norm(end[:2]-goal[:2])),
            execution_noise_amplitude=protocol['execution_uniform_amplitude'] if case['condition']=='execution' else 0,
            appearance_red_blue_gain=protocol['appearance_red_blue_gain'] if case['condition']=='appearance' else 1,
            action_trace_definition='commands denormalized in native units; execution=no new clipping, independent bounded addition replayed from fixed seed')
        Path('result.json').write_text(json.dumps(row,indent=2)+'\n')
    return result
w5.legacy.PlanEvaluator.eval_actions=record
@w5.legacy.hydra.main(version_base=None,config_path=str(ROOT/'external/dino_wm/conf'),config_name='plan_pusht_local')
def main(cfg):return w5.main.__wrapped__(cfg)
if __name__=='__main__':main()
