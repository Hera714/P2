"""CPU final provenance and integrity ledger; no model execution."""
import hashlib,json
from pathlib import Path
import h5py,hdf5plugin,numpy as np
from sklearn.preprocessing import StandardScaler
ROOT=Path('/autodl-fs/data/data/IN-WM')

def main():
    out=ROOT/'reports/week6';provenance={}
    for backend in ['dino','lewm']:
        for label in ['official','trained']:
            p=ROOT/'runs/week6_rollout/extraction_v1'/backend/label/'provenance.json'
            provenance[backend+'_'+label]=json.loads(p.read_text())
    with h5py.File(ROOT/'lewm_storage/datasets/pusht_expert_train.h5') as f:
        a=f['action'][:];a=a[np.isfinite(a).all(1)];scaler=StandardScaler().fit(a)
    provenance['action_normalizers']=dict(lewm_mean=scaler.mean_.tolist(),lewm_scale=scaler.scale_.tolist(),
        dino_mean=[-.0087,.0068],dino_std=[.2019,.2002],
        lewm_scope='Fit to native entire training HDF5 action column, matching official planning; no eval fitting.')
    (out/'model_provenance.json').write_text(json.dumps(provenance,indent=2))
    ledger={}
    for name in ['extract_as_run.py','inventory.json','data_audit.json']:
        p=ROOT/'runs/week6_rollout/preparation'/name
        ledger[name]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for backend in ['dino','lewm']:
        assert (ROOT/'runs/week6_rollout/failure_prediction'/backend/'COMPLETE').exists()
        rows=json.loads((ROOT/'runs/week6_rollout/replay'/backend/'audit.json').read_text())
        assert len(rows)==40 and all(r['replay_match'] for r in rows)
        ledger[backend+'_replays']=dict(n=len(rows),max_error=max(r['replay_max_abs_error'] for r in rows),matches=40)
    (out/'server_integrity.json').write_text(json.dumps(ledger,indent=2))
    print('Server integrity and model/action-normalizer provenance saved')

if __name__=='__main__':main()
