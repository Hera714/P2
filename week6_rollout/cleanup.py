"""Post-push cache cleanup, preserving pooled features and every-step metrics."""
import argparse,csv,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--archive-commit');a=p.parse_args()
    work=ROOT/'runs/week6_rollout';cases=json.loads((ROOT/'data/manifests/w6/rollout_eval.json').read_text())['cases']
    files=[work/'extraction_v1/dino'/label/(c['case_id']+'.npz') for label in ['official','trained'] for c in cases]
    smoke=sorted((work/'dino_smoke_v1').glob('*.npz'))
    for path in files+smoke:
        assert path.is_file() and not path.is_symlink()
        assert path.resolve().is_relative_to(work.resolve())
    plan=dict(compact_dino_eval_files=[str(p) for p in files],remove_redundant_smoke_npz=[str(p) for p in smoke],
        current_bytes=sum(p.stat().st_size for p in files+smoke),
        preserve='All weights/data/W5 state-action trajectories; all W6 pooled train/dev/eval features, state, physical predictions, contacts, per-model-step raw/standardized errors, normalizers, probes, figures/configs/reports and original tensor-audit evidence.')
    if not a.apply:
        (ROOT/'reports/week6/cleanup_plan.json').write_text(json.dumps(plan,indent=2))
        print(json.dumps({k:v for k,v in plan.items() if not isinstance(v,list)},indent=2));return
    if not a.archive_commit:raise ValueError('Verified archive commit required')
    repo=Path('/root/P2')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=repo,text=True).split()[0]
    assert head==remote==a.archive_commit,'Archive must be pushed before cache removal'
    # All handoff artifacts must match the committed archive before cleanup.
    manifest=json.loads((ROOT/'reports/week6/delivery_manifest.json').read_text())
    for name,v in manifest['files'].items():assert sha(ROOT/name)==sha(repo/name)==v['sha256'],name
    receipt=dict(archive_commit=head,compacted=[],removed=[],bytes_freed=0)
    for path in files:
        oldbytes=path.stat().st_size;before=sha(path)
        with np.load(path) as z:
            assert 'truth_visual' in z and 'cache_kind' not in z
            arrays={k:z[k] for k in z.files if k not in ['truth_visual','free_visual','teacher_visual']}
            with np.load(path.parent/'train_latent_stats.npz') as norms:
                for mode in ['free','teacher']:
                    err=(z[mode+'_visual']-z['truth_visual'])**2
                    arrays['mse_'+mode+'_visual']=err.reshape(20,-1).mean(1)
                    arrays['standardized_mse_'+mode+'_visual']=(err/norms['visual_std']**2).reshape(20,-1).mean(1)
            arrays['cache_kind']=np.asarray('compact_visual_metrics_v1')
            # Preserve every retained numeric array exactly.
            tmp=path.with_name(path.stem+'.compact.tmp.npz');np.savez_compressed(tmp,**arrays)
            with np.load(tmp) as compact:
                assert set(compact.files)==set(arrays)
                for k,v in arrays.items():assert np.array_equal(compact[k],v),k
                assert compact['mse_free_visual'].shape==(20,)
        tmp.replace(path)
        freed=oldbytes-path.stat().st_size;receipt['bytes_freed']+=freed
        receipt['compacted'].append(dict(path=str(path),old_sha256=before,new_sha256=sha(path),bytes_freed=freed))
    for path in smoke:
        size=path.stat().st_size;receipt['removed'].append(dict(path=str(path),sha256=sha(path),bytes=size))
        path.unlink();receipt['bytes_freed']+=size
    (ROOT/'reports/week6/cleanup_result.json').write_text(json.dumps(receipt,indent=2))
    print('Compacted',len(files),'raw visual caches; removed',len(smoke),'redundant smoke caches; freed',receipt['bytes_freed'],'bytes')

if __name__=='__main__':main()
