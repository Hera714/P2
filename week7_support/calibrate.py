"""Dev-only pixel/physical feasibility calibration, never tune by model decline."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')
sys.path.insert(0,str(ROOT/'external/dino_wm'));os.environ.setdefault('SDL_VIDEODRIVER','dummy')
from env.pusht.pusht_wrapper import PushTWrapper

def main():
    draft=json.loads((ROOT/'configs/ood/w7_protocol_draft.json').read_text())
    dev=json.loads((ROOT/'splits/w7_dev_tasks.json').read_text());assert len(dev['cases'])==40
    color=[]
    for gain in [.95,.90,.85]:
        ratios=[];rms=[]
        for c in dev['cases']:
            with np.load(c['input_path']) as z:
                image=z['pixels_id'][[0,-1]].astype(float)/255
                background=np.median(image.reshape(-1,3),axis=0)
                mask=np.linalg.norm(image-background,axis=-1)>.15
                gains=np.array([gain,1.,gain])
                contrast=np.linalg.norm(image[mask]-background,axis=-1)
                changed=np.linalg.norm((image[mask]-background)*gains,axis=-1)
                ratios.append(float(changed.mean()/max(contrast.mean(),1e-9)))
                rms.append(float(np.sqrt(np.mean((image*gains-image)**2))))
        color.append(dict(red_blue_gain=gain,mean_contrast_retention=float(np.mean(ratios)),min_contrast_retention=min(ratios),mean_rgb_rms_change=float(np.mean(rms))))
    acceptable=[r for r in color if r['min_contrast_retention']>=.8]
    assert acceptable,'No dev-safe appearance candidate'
    selected_color=min(r['red_blue_gain'] for r in acceptable)
    env=PushTWrapper(with_velocity=True,with_target=True);noise=[]
    try:
        for amp in [.01,.02]:
            successes=[];distances=[];angles=[]
            for c in dev['cases']:
                with np.load(c['input_path']) as z:
                    offset=np.random.default_rng(c['noise_seed']).uniform(-amp,amp,z['reference_actions'].shape)
                    actions=z['reference_actions']+offset
                    _,s=env.rollout(c['environment_seed'],z['requested_id'],actions)
                    goal=z['states_id'][-1]
                    pos=float(np.linalg.norm(s[-1,:4]-goal[:4]));angle=float(abs(np.arctan2(np.sin(s[-1,4]-goal[4]),np.cos(s[-1,4]-goal[4])))*180/np.pi)
                    successes.append(pos<20 and angle<20);distances.append(pos);angles.append(angle)
            noise.append(dict(amplitude=amp,n=40,reference_successes=int(sum(successes)),reference_success_rate=float(np.mean(successes)),mean_joint_position_error=float(np.mean(distances)),mean_angle_error_deg=float(np.mean(angles))))
    finally:env.close()
    acceptable=[r for r in noise if r['reference_success_rate']>=.8]
    assert acceptable,'No dev-feasible execution-noise candidate'
    selected_noise=max(r['amplitude'] for r in acceptable)
    result=dict(dev_only=True,model_outcomes_used=False,color_candidates=color,noise_candidates=noise,
        selection=dict(color_min_contrast_retention=.8,noise_min_reference_success_rate=.8,
            appearance_red_blue_gain=selected_color,execution_uniform_amplitude=selected_noise),
        selection_basis='Largest predeclared perturbation passing pixel visibility / expert-reference feasibility; not chosen for model decline.')
    target=ROOT/'reports/week7/dev_calibration.json';target.write_text(json.dumps(result,indent=2)+'\n')
    draft.update(status='protocol_frozen_after_dev_geometry_and_physical_calibration',appearance_red_blue_gain=selected_color,
        execution_uniform_amplitude=selected_noise,calibration_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        formal_model_outcomes_used_to_choose_parameters=False)
    final=ROOT/'configs/ood/w7_protocol_v1.json'
    text=json.dumps(draft,indent=2)+'\n'
    if final.exists():assert final.read_text()==text,'Frozen protocol cannot change'
    final.write_text(text)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
