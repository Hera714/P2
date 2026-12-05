"""Requirement-level W7 B completion audit; incomplete evidence is not a pass."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/autodl-fs/data/data/IN-WM')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    checks=[];pending=[]
    def check(name,condition,detail=None):
        checks.append(dict(requirement=name,passed=bool(condition),detail=detail))
        if not condition:pending.append(name)
    spec=json.loads((ROOT/'splits/coverage_30_100_v1.json').read_text());task=json.loads((ROOT/'splits/w7_formal_tasks.json').read_text())
    train,dev,formal=[set(spec['roles'][k]) for k in ['train','dev','formal']]
    check('train/dev/formal source-proxy groups disjoint',not train&dev and not train&formal and not dev&formal)
    check('nested whole-group coverage pools',set(spec['coverage30_groups'])<train and len(spec['train30_episodes'])==4040 and len(spec['train100_episodes'])==13635)
    check('60 frozen paired tasks from30 formal groups',len(task['cases'])==60 and set(c['source_group'] for c in task['cases'])==formal)
    check('formal inputs unchanged',all(sha(Path(c['input_path']))==c['input_sha256'] for c in task['cases']))
    for label in ['cov30','cov100']:
        base=ROOT/'runs/week7/coverage_v1'/label;done=(base/'COMPLETE').exists();check(label+' finished10000 updates',done)
        if done:
            state=torch.load(base/'training_last.pth',map_location='cpu',weights_only=False)
            check(label+' actual updates and accumulation',state['step']==10000 and state['micro_seen']==40000)
            check(label+' best/last and reproducibility files',all((base/p).exists() for p in ['training_best.pth','training_last.pth','checkpoints/model_best.pth','checkpoints/model_latest.pth','hydra.yaml','loss.csv','training_protocol.json','initialization_sha256.json','nvidia-smi.txt','code_commit.txt']))
            del state
    initial=[ROOT/f'runs/week7/coverage_v1/{k}/initialization_sha256.json' for k in ['cov30','cov100']]
    check('coverage initial tensors match',all(p.exists() for p in initial) and initial[0].read_text()==initial[1].read_text())
    for backend,n,models in [('dino',720,4),('lewm',480,2)]:
        base=ROOT/f'runs/week7/{backend}/formal_v1';done=(base/'COMPLETE').exists();check(backend+' formal matrix completed',done)
        if done:
            rows=[json.loads(s) for s in (base/'episodes.jsonl').read_text().splitlines()]
            check(backend+' expected records',len(rows)==n and len(set(r['model'] for r in rows))==models)
            check(backend+' native planning and counters valid',all(r['success'] is not None and 0<r['steps']<=75 and 1<=r['mpc_iterations']<=3 and np.isfinite(r['plan_time']) and r['plan_time']>0 and isinstance(r['model_calls'],dict) for r in rows))
            pairs={}
            for r in rows:pairs.setdefault((r['condition'],r['pair_id']),[]).append(r)
            mismatches=[]
            for key,rs in pairs.items():
                for r in rs[1:]:
                    init=np.asarray(r.get('actual_initial_state',r['initial_state']));ref=np.asarray(rs[0].get('actual_initial_state',rs[0]['initial_state']))
                    if not np.allclose(init,ref,rtol=0,atol=1e-6) or not np.allclose(r['goal_state'],rs[0]['goal_state'],rtol=0,atol=1e-6):mismatches.append(key)
            check(backend+' actual starts/goals paired across weights',not mismatches,detail=mismatches)
            traces=True
            for r in rows:
                short=r['model'].replace(backend+'_','');folder=Path(r.get('artifact_dir',base/short/r['condition']/r['case_id']))
                with np.load(folder/'trajectory.npz') as z:
                    act=z['environment_actions'].reshape(-1,2);cmd=z['commanded_actions'].reshape(-1,2)
                    expected=cmd.copy()
                    if r['condition']=='execution':expected=expected+np.random.default_rng(r['noise_seed']).uniform(-.02,.02,cmd.shape)
                    traces&=len(act)>=r['steps'] and np.allclose(act,expected,atol=2e-7)
            check(backend+' command/executed action trace consistency',traces)
        labels=['official','trained','cov30','cov100'] if backend=='dino' else ['official','trained']
        check(backend+' train/dev probe and fixed-action rollout completed',all((ROOT/f'runs/week7/rollout_v1/{backend}/{label}/COMPLETE').exists() for label in labels))
        check(backend+' selected-case actual replay and native cost diagnostic completed',(ROOT/f'runs/week7/diagnostics_v1/{backend}/COMPLETE').exists())
    check('core tables and readable report exist',all((ROOT/'reports/week7'/p).exists() for p in ['README.md','ood_table.csv','paired_effects.csv','coverage_effects.csv','failure_types.csv','episode_core.csv','reference_rollout.csv','probe_metrics.csv','w7_failure_analysis.md']))
    result=dict(B_complete=not pending,pending=pending,checks=checks,scope='W7 B evaluation completion, not automatic G7 mechanism-discovery pass')
    (ROOT/'reports/week7/B_completion_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if pending:raise SystemExit(2)
if __name__=='__main__':main()
