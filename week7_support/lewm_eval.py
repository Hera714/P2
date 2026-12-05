"""W7 interventions around W5 adapters; preserve native solver and task success."""
import os,sys,json
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');sys.path.insert(0,str(ROOT))
os.environ.setdefault('STABLEWM_HOME',str(ROOT/'lewm_storage'))
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import torch
from src.adapters.lewm import ModelAdapter
from src.eval.lewm_runner import EpisodeRunner
from stable_worldmodel.envs.pusht.env import PushT
ACTIVE={}
protocol=json.loads((ROOT/'configs/ood/w7_protocol_v1.json').read_text())
encode=ModelAdapter.encode_obs
def color_encode(self,info):
    if ACTIVE.get('condition')=='appearance':
        info=dict(info)
        for key in ['pixels','goal']:
            if key not in info or not torch.is_tensor(info[key]) or info[key].ndim<4:continue
            x=info[key];shape=[1]*x.ndim;shape[-3]=3
            mean=x.new_tensor([.485,.456,.406]).reshape(shape);std=x.new_tensor([.229,.224,.225]).reshape(shape)
            gain=x.new_tensor([protocol['appearance_red_blue_gain'],1.,protocol['appearance_red_blue_gain']]).reshape(shape)
            info[key]=((x*std+mean)*gain-mean)/std
    return encode(self,info)
ModelAdapter.encode_obs=color_encode
step=PushT.step
def noisy_step(self,action):
    command=np.asarray(action).copy()
    if ACTIVE.get('recording'):
        actual=command.copy()
        if ACTIVE.get('condition')=='execution':
            amp=protocol['execution_uniform_amplitude'];actual=actual+ACTIVE['rng'].uniform(-amp,amp,actual.shape)
        ACTIVE['commands'].append(command);ACTIVE['actions'].append(actual.copy())
        action=actual
    return step(self,action)
PushT.step=noisy_step
run=EpisodeRunner.run
def episode(self,world,policy,planner,dataset,case,output,*args,**kwargs):
    ACTIVE.clear();ACTIVE.update(condition=case['condition'],rng=np.random.default_rng(case['noise_seed']),commands=[],actions=[],recording=True)
    try:
        result=run(self,world,policy,planner,dataset,case,output,*args,**kwargs)
        path=Path(output)/'trajectory.npz'
        with np.load(path) as z:arrays=dict(z)
        commands=np.asarray(ACTIVE['commands']);actual=np.asarray(ACTIVE['actions'])
        assert len(actual)==result['steps'],(len(actual),result['steps'])
        assert np.allclose(commands,arrays['environment_actions'],atol=1e-7)
        arrays.update(commanded_actions=commands,environment_actions=actual)
        np.savez_compressed(path,**arrays)
        expected=np.asarray(case['ood_initial' if case['condition']=='ood' else 'id_initial'])
        result.update(w7_protocol=protocol['protocol_id'],task_pair_id=case['pair_id'],
            actual_reset_vs_dino_max_abs=float(np.max(np.abs(expected-np.asarray(result['initial_state'])))),
            execution_noise_amplitude=protocol['execution_uniform_amplitude'] if case['condition']=='execution' else 0,
            appearance_red_blue_gain=protocol['appearance_red_blue_gain'] if case['condition']=='appearance' else 1,
            object_position_error=float(np.linalg.norm(np.asarray(result['final_state'])[2:4]-np.asarray(result['goal_state'])[2:4])),
            pusher_position_error=float(np.linalg.norm(np.asarray(result['final_state'])[:2]-np.asarray(result['goal_state'])[:2])))
        (Path(output)/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:ACTIVE['recording']=False
EpisodeRunner.run=episode
if __name__=='__main__':
    from week5_lewm.run import main
    main()
