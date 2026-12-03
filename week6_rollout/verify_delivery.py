"""Verify the delivered evidence at artifact scope, without loading models."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
m=json.loads((ROOT/'reports/week6/delivery_manifest.json').read_text())
for name,v in m['files'].items():
    p=ROOT/name
    assert p.is_file(),name
    assert p.stat().st_size==v['bytes'],name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256'],name
rows=list(csv.DictReader((ROOT/'reports/rollout_horizon.csv').open()))
assert len(rows)==288
assert all(int(r['windows'])==30 and int(r['source_episodes'])==10 for r in rows)
qa=json.loads((ROOT/'reports/week6/figure_qa.json').read_text())
assert len(qa)==18 and all(r['collision_exit']==r['text_exit']==0 for r in qa)
for backend in ['dino','lewm']:
    values=json.loads((ROOT/f'reports/week6/failure/{backend}/results.json').read_text())
    assert len(values)==40 and all(r['replay_match'] for r in values)
    ranking=json.loads((ROOT/f'reports/week6/{backend}_ranking_diagnostic.json').read_text())
    assert any(r['predicting_model']==r['source_model'] and 'forward_model_ranking_error' in r['diagnosis'] and r['candidates']['reference']['physical']['success'] for r in ranking)
    adapter=json.loads((ROOT/f'reports/week6/{backend}_shared_adapter_check.json').read_text())
    assert adapter['native_vs_shared_adapter_max_abs']==0
train=json.loads((ROOT/'data/manifests/w6/probe_train.json').read_text())['cases']
dev=json.loads((ROOT/'data/manifests/w6/probe_dev.json').read_text())['cases']
evaluation=json.loads((ROOT/'data/manifests/w6/rollout_eval.json').read_text())['cases']
assert len(train)==64 and len(dev)==16 and len(evaluation)==30
assert not {c['group'] for c in train}&{c['group'] for c in dev}
assert not {c['group'] for c in train+dev}&{c['group'] for c in evaluation}
audit=json.loads((ROOT/'reports/week6/preparation/data_audit.json').read_text())
for role,expected in audit['manifest_sha256'].items():
    assert hashlib.sha256((ROOT/f'data/manifests/w6/{role}.json').read_bytes()).hexdigest()==expected
paired=list(csv.DictReader((ROOT/'reports/week6/w5_budget_paired_transitions.csv').open()))
assert len(paired)==8
for r in paired:
    assert int(r['gained'])-int(r['lost'])==int(r['net'])==int(r['successes_after'])-int(r['successes_before'])
events=list(csv.DictReader((ROOT/'reports/week6/contact_event_summary.csv').open()))
assert len(events)==4
for r in events:
    assert sum(int(r[k]) for k in ['eligible','no_contact','no_pre_contact_prediction','contact_after_last_full_model_step'])==20
assert len(json.loads((ROOT/'reports/week6/w5_reference/budget_cases.json').read_text())['records'])==720
report=(ROOT/'reports/week6/README.md').read_text(encoding='utf-8')
assert report.index('## C.')<report.index('## 产物与复现')
assert '不是置信区间' in report and '未执行上述新训练' in report
probe=list(csv.DictReader((ROOT/'reports/probe_metrics.csv').open()))
assert len(probe)==208
assert {r['mode'] for r in probe}=={'real_encoding','free','teacher_forced_one_step'}
for role in ['probe_train','probe_dev','rollout_eval']:
    canonical=json.loads((ROOT/f'data/manifests/w6/{role}.json').read_text())
    suffix='eval' if role=='rollout_eval' else role
    alias=json.loads((ROOT/f'data/manifests/w6_rollout_{suffix}.json').read_text())
    assert alias['cases']==canonical['cases']
gates=json.loads((ROOT/'reports/week6/gate_g6_checklist.json').read_text())
assert all(r['status']=='passed' for r in gates['requirements'])
print(json.dumps(dict(core_files_verified=len(m['files']),aggregate_metric_rows=len(rows),
    figure_groups=18,verified_replays=80,probe_train_groups=64,probe_dev_groups=16,
    main_eval_windows=30,main_eval_sources=10,local_prediction_ranking_evidence='both_backends',
    remaining_gpu_work=False),indent=2))
