"""CPU-only research diagnostics reusing completed W5/W6 records."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def writecsv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def export(root):
    data=[];sources={}
    for backend,base in [('dino','runs/week5_dino/budget_v2_v1'),('lewm','runs/week5_lewm/budget_v1')]:
        for budget in [10,30,60]:
            for offset in [0,100000,200000]:
                p=root/base/f'iterations{budget}_seedoffset{offset}'/'episodes.jsonl'
                sources[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
                for row in map(json.loads,p.read_text().splitlines()):
                    assert row['success'] is not None
                    seed=row.get('planner_sample_seed',row.get('planner_seed'))
                    assert seed is not None
                    data.append(dict(backend=backend,budget=budget,offset=offset,
                        model=row['model'].removeprefix('lewm_'),case_id=row['case_id'],episode=row['episode_id'],
                        seed=seed,success=row['success'],
                        initial_state=row['initial_state'],goal_state=row['goal_state']))
    out=root/'reports/week6/w5_reference';out.mkdir(parents=True,exist_ok=True)
    (out/'budget_cases.json').write_text(json.dumps(dict(records=data,source_sha256=sources),indent=2))
    print('Exported',len(data),'existing W5 records; no evaluation run')

def analyze(root):
    out=root/'reports/week6';budget=json.loads((out/'w5_reference/budget_cases.json').read_text())['records']
    transitions=[];contact_summary=[];contact_detail=[];associations=[];association_detail=[]
    for backend in ['dino','lewm']:
        for model in ['official','trained']:
            bybudget={b:{(r['case_id'],r['offset']):r for r in budget if r['backend']==backend and r['model']==model and r['budget']==b} for b in [10,30,60]}
            for before,after in [(10,30),(30,60)]:
                x,y=bybudget[before],bybudget[after];assert set(x)==set(y) and len(x)==60
                for key in x:
                    assert x[key]['seed'] is not None
                    assert x[key]['seed']==y[key]['seed']
                    assert np.allclose(x[key]['initial_state'],y[key]['initial_state'],atol=1e-6,rtol=0)
                    assert np.allclose(x[key]['goal_state'],y[key]['goal_state'],atol=1e-6,rtol=0)
                gained=sum(not x[k]['success'] and y[k]['success'] for k in x)
                lost=sum(x[k]['success'] and not y[k]['success'] for k in x)
                transitions.append(dict(backend=backend,model=model,before=before,after=after,
                    paired_runs=60,source_episodes=len(set(r['episode'] for r in x.values())),
                    successes_before=sum(r['success'] for r in x.values()),successes_after=sum(r['success'] for r in y.values()),
                    gained=gained,lost=lost,net=gained-lost))
            rs=[r for r in json.loads((out/f'failure/{backend}/results.json').read_text()) if r['model']==model]
            groups={};events=[];excluded={'no_contact':0,'no_pre_contact_prediction':0,'contact_after_last_full_model_step':0}
            for r in rs:
                with np.load(out/f'failure/{backend}/{model}_{r["case_id"]}.npz') as z:
                    error=z['mse_visual' if backend=='dino' else 'mse_embedding']
                    groups.setdefault(r['source_episode'],[]).append((float(error[0]),float(r['success'])))
                    hit=np.flatnonzero(z['contact'])
                    if not len(hit):excluded['no_contact']+=1;continue
                    first=int(hit[0])+1;pre=(first-1)//5;post=(first+4)//5
                    if pre<1:excluded['no_pre_contact_prediction']+=1;continue
                    if post>len(error):excluded['contact_after_last_full_model_step']+=1;continue
                    change=float(error[post-1]-error[pre-1]);events.append(change)
                    contact_detail.append(dict(backend=backend,model=model,case_id=r['case_id'],episode=r['source_episode'],
                        first_contact_control_step=first,pre_model_step=pre,post_model_step=post,
                        pre_error=float(error[pre-1]),post_error=float(error[post-1]),change=change))
            contact_summary.append(dict(backend=backend,model=model,total=len(rs),eligible=len(events),
                eligible_sources=len(set(r['episode'] for r in contact_detail if r['backend']==backend and r['model']==model)),
                increased=sum(v>0 for v in events),median_change=float(np.median(events)) if events else None,**excluded))
            ids=sorted(groups);xy=np.array([np.mean(groups[s],0) for s in ids])
            for source,(e,s) in zip(ids,xy):association_detail.append(dict(backend=backend,model=model,source_episode=source,mean_first_error=e,success_fraction=s,windows=len(groups[source])))
            rho=float(spearmanr(xy[:,0],xy[:,1]).statistic)
            leave=[]
            for i in range(len(ids)):
                v=np.delete(xy,i,0)
                if np.ptp(v[:,0]) and np.ptp(v[:,1]):leave.append(float(spearmanr(v[:,0],v[:,1]).statistic))
            associations.append(dict(backend=backend,model=model,sources=len(ids),windows=len(rs),rho=rho,
                leave_one_source_min=min(leave) if leave else None,leave_one_source_max=max(leave) if leave else None,
                valid_leave_one_source=len(leave),scope='source-level descriptive sensitivity, not confidence interval or causal effect'))
    writecsv(out/'w5_budget_paired_transitions.csv',transitions)
    writecsv(out/'contact_event_summary.csv',contact_summary)
    if contact_detail:writecsv(out/'contact_event_detail.csv',contact_detail)
    writecsv(out/'error_success_source_groups.csv',association_detail)
    writecsv(out/'error_success_sensitivity.csv',associations)
    print(json.dumps(dict(budget_transitions=transitions,contact=contact_summary,associations=associations),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--export-w5',action='store_true');a=p.parse_args()
    (export if a.export_w5 else analyze)(a.root)
