"""Pack frozen W7 tasks; state[0] is the reset request, not a measured label."""
import argparse,json,hashlib
from pathlib import Path
import h5py
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','formal'],required=True);a=p.parse_args()
    source=json.loads((ROOT/f'splits/w7_{a.split}_tasks.json').read_text())
    for condition in ['id','ood','appearance','execution']:
        out=ROOT/f'runs/week7/task_inputs/lewm_{a.split}_{condition}.h5'
        manifest=ROOT/f'splits/w7_lewm_{a.split}_{condition}.json'
        if out.exists() and manifest.exists():continue
        arrays={k:[] for k in ['pixels','state','proprio','action','episode_idx','step_idx']};cases=[]
        for i,c in enumerate(source['cases']):
            side='ood' if condition=='ood' else 'id'
            with np.load(c['input_path']) as z:
                measured=z['states_'+side].copy();state=measured.copy();state[0]=z['requested_'+side]
                arrays['pixels'].append(z['pixels_'+side]);arrays['state'].append(state)
                arrays['proprio'].append(measured[:,[0,1,5,6]].astype('float32'))
                arrays['action'].append(np.vstack([z['reference_actions'],np.zeros((1,2))]).astype('float32'))
            arrays['episode_idx'].append(np.full(26,i));arrays['step_idx'].append(np.arange(26))
            cases.append(dict(c,case_id=c['case_id'],episode_id=i,start_step=0,condition=condition,
                planner_sample_seed=c['planner_seed'],episode_generation_seed=20261207,
                source_role='W7_group_disjoint_'+a.split,source_split='pusht_noise/train'))
        tmp=out.with_suffix('.tmp')
        with h5py.File(tmp,'w',libver='latest') as f:
            for k,v in arrays.items():f.create_dataset(k,data=np.concatenate(v),compression='gzip',compression_opts=1)
            f['ep_len']=np.full(len(cases),26,dtype='int32');f['ep_offset']=np.arange(len(cases),dtype='int64')*26
        tmp.replace(out)
        manifest.write_text(json.dumps(dict(cases=cases,dataset=str(out),dataset_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            reset_contract='state[0] stores requested reset, remaining rows measured; proprio always measured; original training normalizers unchanged'),indent=2)+'\n')
        print('PACKED',a.split,condition,len(cases),flush=True)
if __name__=='__main__':main()
