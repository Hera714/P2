"""Read-only aggregation of existing W5 runs; no model loads or new evaluations."""
import json,sys,statistics
from pathlib import Path
from collections import Counter
ROOT=Path('/autodl-fs/data/data/IN-WM')
sys.path.insert(0,str(ROOT/'week5_dino'))
from report import cluster_ci,quantile

def read(folder):
    return [json.loads(x) for x in (folder/'episodes.jsonl').read_text().splitlines() if x.strip()]

def summarize(rows):
    result=[]
    assert all(x.get('success') is not None and x.get('returncode',0)==0 for x in rows)
    for model in sorted({x['model'] for x in rows}):
        rs=[x for x in rows if x['model']==model]
        ci=cluster_ci([dict(x,episode_id=x.get('source_episode_id',x['episode_id'])) for x in rs])
        timekey='plan_time' if all('plan_time' in x for x in rs) else 'plan_and_final_eval_seconds'
        def values(key):return [float(x[key]) for x in rs if x.get(key) is not None]
        def avg(key):
            a=values(key);return statistics.mean(a) if a else None
        def mean_call(key,fallback):
            a=[x['model_calls'][key] if key in x.get('model_calls',{}) else x.get(fallback) for x in rs]
            a=[x for x in a if x is not None];return statistics.mean(a) if a else None
        result.append(dict(model=model,n=len(rs),source_episodes=len({x.get('source_episode_id',x['episode_id']) for x in rs}),
            successes=sum(x['success'] for x in rs),success_rate=avg('success'),cluster_ci=ci,
            time_key=timekey,time_scope=rs[0].get('plan_time_scope',timekey),mean_time=avg(timekey),
            p50_time=quantile(values(timekey),.5),p95_time=quantile(values(timekey),.95),
            mean_steps=avg('steps'),mean_mpc=avg('mpc_iterations'),
            mean_rollout_calls=mean_call('candidate_rollout_batches','cem_rollout_calls') if 'cem_rollout_calls' in rs[0] else mean_call('rollout_batches','cem_rollout_calls'),
            mean_predict_calls=mean_call('candidate_predictor_batches','predict_forward_calls') if 'predict_forward_calls' in rs[0] else mean_call('predict_batches','predict_forward_calls'),
            mean_candidates=mean_call('candidate_sequences','candidate_sequences'),mean_score=avg('score'),
            mean_position_error=avg('position_error'),mean_angle_error_deg=avg('angle_error_deg'),
            failure_reasons=dict(Counter(x['failure_reason'] for x in rs if not x['success']))))
    return result

def main():
    data={}
    for split in ['smoke','validation','formal']:
        for family,folder in [('dino',ROOT/'runs/week5_dino'/f'{split}_mpc3_v1'),('lewm',ROOT/'runs/week5_lewm/serial_v1'/split)]:
            data[f'{family}_{split}']=summarize(read(folder))
    for family,name in [('dino','week5_dino/budget_v2_v1'),('lewm','week5_lewm/budget_v1')]:
        base=ROOT/'runs'/name;by={}
        for steps in [10,30,60]:
            rows=[]
            for offset in [0,100000,200000]:
                folder=base/f'iterations{steps}_seedoffset{offset}'
                assert (folder/'COMPLETE').exists();rows.extend(read(folder))
            assert len(rows)==120;by[steps]=rows
            data[f'{family}_budget_{steps}']=summarize(rows)
        baseline={(x['model'],x['case_id'],x.get('planner_seed',x.get('planner_sample_seed'))):x for x in by[30]}
        changes=[]
        for steps in [10,60]:
            for model in sorted({x['model'] for x in by[steps]}):
                rs=[x for x in by[steps] if x['model']==model];deltas=[];rescued=lost=0
                for x in rs:
                    b=baseline[x['model'],x['case_id'],x.get('planner_seed',x.get('planner_sample_seed'))]
                    for key in ['initial_state','goal_state']:assert all(abs(u-v)<=1e-5 for u,v in zip(x[key],b[key]))
                    rescued+=bool(x['success'] and not b['success']);lost+=bool(b['success'] and not x['success'])
                    deltas.append(dict(episode_id=x['episode_id'],success=float(x['success'])-float(b['success'])))
                changes.append(dict(model=model,compared_iterations=steps,rescued=rescued,lost=lost,n=len(rs),
                                    delta=statistics.mean(x['success'] for x in deltas),cluster_ci=cluster_ci(deltas)))
        data[family+'_budget_changes']=changes
    data['jepa_common20']=summarize(read(ROOT/'runs/week5_jepa/smoke_reference_v1'))
    data['lewm_common20']=summarize(read(ROOT/'runs/week5_lewm/common_smoke20_v1'))
    Path('/tmp/w5_all_outputs.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
