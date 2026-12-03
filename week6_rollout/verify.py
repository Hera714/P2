"""Post-extraction scientific contract checks, with explicit pass/fail evidence."""
import json,pickle
from pathlib import Path
import numpy as np
import torch,h5py,hdf5plugin
ROOT=Path('/autodl-fs/data/data/IN-WM')

def main():
    checks={};base=ROOT/'runs/week6_rollout/extraction_v1'
    cases=json.loads((ROOT/'data/manifests/w6/rollout_eval.json').read_text())['cases']
    for backend in ['dino','lewm']:
        for model in ['official','trained']:
            folder=base/backend/model
            assert (folder/'COMPLETE').exists()
            maximum=0
            for c in cases:
                with np.load(folder/(c['case_id']+'.npz')) as z:
                    if 'cache_kind' in z:
                        raise RuntimeError('Full visual tensor audit requires raw extraction cache. Historical contract_checks.json is retained; do not replace it with a weaker check. Regenerate to a NEW extraction output if full tensor re-audit is needed.')
                    for key in ['visual','proprio','embedding']:
                        if 'free_'+key not in z:continue
                        assert z['free_'+key].shape==z['truth_'+key].shape==z['teacher_'+key].shape
                        assert z['free_'+key].shape[1]==20
                        maximum=max(maximum,float(np.max(np.abs(z['free_'+key][:,0]-z['teacher_'+key][:,0]))))
                        assert np.isfinite(z['free_'+key]).all()
            assert maximum<1e-4,(backend,model,maximum)
            checks[f'{backend}_{model}']=dict(cases=len(cases),first_free_teacher_max_abs=maximum,finite=True)
    maximum=0
    for c in cases:
        with np.load(base/'dino/official'/(c['case_id']+'.npz')) as x,np.load(base/'dino/trained'/(c['case_id']+'.npz')) as y:
            maximum=max(maximum,float(np.abs(x['truth_visual']-y['truth_visual']).max()))
    checks['dino_real_visual_shared_max_abs']=maximum
    state=torch.load(ROOT/'data/pusht_noise/train/states.pth',map_location='cpu').numpy()
    vel=torch.load(ROOT/'data/pusht_noise/train/velocities.pth',map_location='cpu').numpy()
    lengths=pickle.load(open(ROOT/'data/pusht_noise/train/seq_lengths.pkl','rb'))
    differences=[]
    with h5py.File(ROOT/'lewm_storage/datasets/pusht_expert_train.h5') as f:
        assert np.array_equal(f['ep_len'][:],lengths)
        for ep in np.linspace(0,len(lengths)-1,32,dtype=int):
            start=int(f['ep_offset'][ep]);n=lengths[ep]
            expected=np.concatenate([state[ep,:n],vel[ep,:n]],-1)
            differences.append(float(np.abs(expected-f['state'][start:start+n]).max()))
    checks['lewm_h5_matches_dino_train_sampled']=dict(episodes=32,max_state_abs=max(differences),all_episode_lengths_equal=True)
    for label in ['best','last']:
        p=ROOT/'runs/reproduction/lewm/checkpoints/completed_step10000'/(label+'.ckpt')
        checks['lewm_'+label+'_global_step']=int(torch.load(p,map_location='cpu',weights_only=False)['global_step'])
    (ROOT/'reports/week6/contract_checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
