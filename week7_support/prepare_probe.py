"""Freeze probe-only train/dev inputs with no formal-group labels in fitting."""
import json,pickle,hashlib
from pathlib import Path
import numpy as np
import torch
from decord import VideoReader
ROOT=Path('/autodl-fs/data/data/IN-WM')
def main():
    spec=json.loads((ROOT/'splits/coverage_30_100_v1.json').read_text())
    out=ROOT/'runs/week7/probe_inputs';out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/pusht_noise/train'
    states=torch.load(source/'states.pth',map_location='cpu').numpy();vel=torch.load(source/'velocities.pth',map_location='cpu').numpy()
    states=np.concatenate([states,vel],-1);lengths=pickle.load(open(source/'seq_lengths.pkl','rb'))
    entries=[]
    for role,groups in [('probe_train',sorted(spec['roles']['train'])[:64]),('probe_dev',sorted(spec['roles']['dev']))]:
        for gid in groups:
            ep=spec['groups'][gid]['episodes'][0];frames=np.unique(np.linspace(0,lengths[ep]-1,8,dtype=int))
            cid=f'{role}_{ep:05d}';file=out/(cid+'.npz')
            if not file.exists():
                reader=VideoReader(str(source/'obses'/f'episode_{ep:03d}.mp4'),num_threads=1)
                np.savez_compressed(file,pixels=reader.get_batch(frames).asnumpy(),state=states[ep,frames])
            entries.append(dict(case_id=cid,role=role,source_group=gid,episode=ep,frames=frames.tolist(),path=str(file),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        print('PROBE_INPUTS_READY',role,len(groups),flush=True)
    path=ROOT/'splits/w7_probe_v1.json';text=json.dumps(dict(cases=entries,
        train_groups=64,dev_groups=20,formal_groups_used=False,
        grouping='initial object pose rounded0.001 proxy, not verified original demonstration identity'),indent=2)+'\n'
    if path.exists():assert path.read_text()==text
    path.write_text(text)
if __name__=='__main__':main()
