"""Audit completed cases before larger runs; validate actual noisy action replay."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--backend',choices=['dino','lewm'],required=True);p.add_argument('--expected-cases',type=int,default=8);a=p.parse_args()
    base=Path(a.input);assert (base/'COMPLETE').exists(),'Incomplete suite'
    rows=[json.loads(s) for s in (base/'episodes.jsonl').read_text().splitlines()];checks=[]
    assert len(rows)==a.expected_cases,('Incomplete requested preflight matrix',len(rows),a.expected_cases)
    for r in rows:
        if a.backend=='lewm':
            label=r['model'].removeprefix('lewm_')
            path=Path(r['artifact_dir'])/'trajectory.npz' if 'artifact_dir' in r else base/r['condition']/label/r['case_id']/'trajectory.npz'
            if not path.exists():
                matches=[d/label/r['case_id']/'trajectory.npz' for d in sorted(base.glob(r['condition']+'_retry*')) if (d/'COMPLETE').exists()]
                assert matches,'Missing completed trajectory';path=matches[-1]
        else:
            label=r['model'].replace('dino_','');path=base/label/r['condition']/r['case_id']/'trajectory.npz'
        with np.load(path) as z:
            actions=z['environment_actions'].reshape(-1,2);commands=z['commanded_actions'].reshape(-1,2)
            states=z['states'].reshape(-1,7);n=r['steps']
        if r['condition']=='execution':
            expected=commands+np.random.default_rng(r['noise_seed']).uniform(-.02,.02,commands.shape)
            assert np.allclose(actions,expected,atol=2e-7)
        else:assert np.array_equal(actions,commands)
        assert np.isfinite(states).all() and np.isfinite(actions).all()
        replay_error=None
        if a.backend=='dino':
            sys.path.insert(0,str(ROOT/'external/dino_wm'))
            from env.pusht.pusht_wrapper import PushTWrapper
            env=PushTWrapper(with_velocity=True,with_target=True)
            try:
                with np.load(r['input_path']) as z:initial=z['requested_ood' if r['condition']=='ood' else 'requested_id']
                _,replayed=env.rollout(r['environment_seed'],initial,actions[:n])
                replay_error=float(np.max(np.abs(replayed-states[:n+1])))
                assert replay_error<1e-3,('Recorded executed actions do not reproduce native trajectory',replay_error)
            finally:env.close()
        assert n<=75 and 1<=r['mpc_iterations']<=3
        checks.append(dict(model=r['model'],condition=r['condition'],steps=n,success=r['success'],
            action_trace_valid=True,replay_max_abs=replay_error,reset_max_abs=r.get('actual_reset_vs_dino_max_abs')))
    result=dict(passed=True,cases=checks,validation='Finite native outputs; budget; deterministic injected action trace; native pair_check separately retained')
    (base/'preflight_validation.json').write_text(json.dumps(result,indent=2)+'\n');print('W7_PREFLIGHT_AUDIT_PASS',a.backend,flush=True)
if __name__=='__main__':main()
