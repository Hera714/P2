"""Refresh contact-only annotations after body-filtered CPU instrumentation."""
import json
import numpy as np
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM')
for backend in ['dino','lewm']:
    replay=ROOT/'runs/week6_rollout/replay'/backend
    actual={(r['model'],r['case_id']):r for r in json.loads((replay/'audit.json').read_text())}
    folder=ROOT/'runs/week6_rollout/failure_prediction'/backend
    rows=json.loads((folder/'results.json').read_text())
    for r in rows:
        new=actual[(r['model'],r['case_id'])]
        assert new['replay_match']
        for k in ['contact_steps','first_contact_step','contact_definition']:r[k]=new[k]
        file=folder/f'{r["model"]}_{r["case_id"]}.npz'
        with np.load(file) as z:arrays=dict(z)
        with np.load(replay/f'{r["model"]}_{r["case_id"]}.npz') as z:arrays['contact']=z['contact']
        np.savez_compressed(file,**arrays)
    (folder/'results.json').write_text(json.dumps(rows,indent=2))
print('Contact annotations refreshed; model predictions unchanged')
