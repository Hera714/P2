"""Descriptive training coverage audit; never tune formal conditions here."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    spec=json.loads((ROOT/'splits/coverage_30_100_v1.json').read_text());train=spec['roles']['train'];small=spec['coverage30_groups']
    states=np.array([spec['groups'][g]['initial_object_pose'] for g in train]);subset=np.array([spec['groups'][g]['initial_object_pose'] for g in small])
    xe=np.quantile(states[:,0],[0,.25,.5,.75,1]);ye=np.quantile(states[:,1],[0,.25,.5,.75,1])
    def cells(s):
        return set(zip(np.clip(np.searchsorted(xe,s[:,0],side='right')-1,0,3),np.clip(np.searchsorted(ye,s[:,1],side='right')-1,0,3),np.floor((s[:,2]%(2*np.pi))/(2*np.pi)*8).astype(int)))
    rows=[]
    for label,s,eps in [('30',subset,spec['train30_episodes']),('100',states,spec['train100_episodes'])]:
        rows.append(dict(coverage=label,episodes=len(eps),initial_pose_groups=len(s),occupied_xy_angle_cells=len(cells(s)),
            object_x_quantiles=np.quantile(s[:,0],[0,.05,.25,.5,.75,.95,1]).tolist(),object_y_quantiles=np.quantile(s[:,1],[0,.05,.25,.5,.75,.95,1]).tolist(),
            planned_optimizer_updates=10000,effective_batch=32,planned_sample_presentations=320000))
    report=dict(rows=rows,bin_definition=dict(x_train100_quartile_edges=xe.tolist(),y_train100_quartile_edges=ye.tolist(),angle_bins=8,angle_period=2*np.pi),
        diagnostic_only=True,formal_outcomes_used=False,
        interpretation='30% removes whole initial-pose proxy groups and reduces observed occupied configuration cells; this is not proof that all removed physical state regions disappear from remaining full trajectories.')
    out=ROOT/'reports/week7';out.mkdir(parents=True,exist_ok=True);(out/'coverage_source_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    protocol=ROOT/'configs/ood/w7_protocol_v1.json';tasks=ROOT/'splits/w7_formal_tasks.json'
    manifest=dict(protocol=str(protocol),protocol_sha256=sha(protocol),formal_tasks=str(tasks),formal_tasks_sha256=sha(tasks),
        coverage_manifest_sha256=sha(ROOT/'splits/coverage_30_100_v1.json'),diagnostic_selection_sha256=sha(ROOT/'configs/ood/w7_diagnostic_selection_v1.json'),
        definition='Initial-coordinate tail support shift; not strictly globally unseen region',
        exact_tasks=json.loads(tasks.read_text())['cases'],paired_cases=60,source_proxy_groups=30,
        official_prior_training_exposure='unknown',legacy_custom_prior_exposure='original full training pool; formal source groups only held out for new coverage training',
        normalization_prior='Original fixed DINO normalizers retained; no claim of strict no-prior-statistic exposure')
    target=ROOT/'splits/ood_manifest_v1.json';text=json.dumps(manifest,indent=2)+'\n'
    if target.exists():assert target.read_text()==text,'Frozen registration differs'
    target.write_text(text)
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
