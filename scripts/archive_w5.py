"""Build compact W5 release and exact cleanup inventory; never delete here."""
import json,hashlib,shutil,csv
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');REPO=Path('/root/P2')
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)

for folder in ['week5_dino','week5_lewm','week5_jepa']:
    for src in (ROOT/folder).iterdir():
        if src.is_file() and src.suffix in ['.py','.sh','.md'] and src.name!='run_before_v2.py':copy(src,REPO/folder/src.name)
    for src in (ROOT/folder/'manifests').glob('*.json'):copy(src,REPO/folder/'manifests'/src.name)
for name in ['src/adapters/dino.py','src/adapters/lewm.py','src/eval/episode_runner.py','src/eval/lewm_runner.py']:
    copy(ROOT/name,REPO/name)
for src in (ROOT/'configs/eval').glob('*.json'):copy(src,REPO/'configs/eval'/src.name)
for name in ['w5_evaluation_contract.md','w5_remaining_status.md']:
    p=ROOT/'docs'/name
    if p.exists():copy(p,REPO/'docs'/name)
for path in (ROOT/'reports/w5_final').iterdir():
    if path.is_file() and path.suffix in ['.json','.csv','.md','.png','.pdf','.svg'] and '.alignment.' not in path.name:
        copy(path,REPO/'reports/w5_final'/path.name)

runs=[]
for split in ['smoke','validation','formal']:
    runs.append((ROOT/'runs/week5_lewm/serial_v1'/split,2*dict(smoke=20,validation=50,formal=100)[split]))
for family,folder in [('dino','runs/week5_dino/budget_v2_v1'),('lewm','runs/week5_lewm/budget_v1')]:
    for steps in [10,30,60]:
        for offset in [0,100000,200000]:runs.append((ROOT/folder/f'iterations{steps}_seedoffset{offset}',40))
runs +=[(ROOT/'runs/week5_lewm/common_smoke20_v1',40),(ROOT/'runs/week5_jepa/smoke_reference_v1',20)]
archive=[]
for source,count in runs:
    target=REPO/source.relative_to(ROOT)
    rows=[json.loads(x) for x in (source/'episodes.jsonl').read_text().splitlines() if x.strip()]
    assert len(rows)==count and all(x.get('success') is not None and x.get('returncode',0)==0 for x in rows)
    assert len({(x['model'],x['case_id'],x.get('planner_seed',x.get('planner_sample_seed'))) for x in rows})==count
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.json','.jsonl','.csv','.yaml']:
            if 'before_resume' in p.name:copy(p,target/'resume_history'/p.name)
            else:copy(p,target/p.name)
    trace=[]
    for p in source.rglob('planner_events.json'):
        trace.append(dict(case_path=str(p.parent.relative_to(source)),events=json.loads(p.read_text())))
    for p in source.glob('*/*/logs.json'):
        trace.append(dict(case_path=str(p.parent.relative_to(source)),metrics=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]))
    if trace:
        with (target/'planning_trace.jsonl').open('w') as f:
            for x in trace:f.write(json.dumps(x)+'\n')
    native=[]
    for p in source.rglob('eval.csv'):
        native.append(dict(path=str(p.relative_to(source)),rows=list(csv.DictReader(p.open()))))
    if native:
        (target/'native_eval_metrics.json').write_text(json.dumps(native,indent=2)+'\n')
    for model in sorted({x['model'] for x in rows}):
        row=next(x for x in rows if x['model']==model)
        case=Path(row.get('artifact_dir',str(source/('official' if model.endswith('official') else 'trained')/row['case_id'])))
        if not case.exists():case=source/model.removeprefix('lewm_')/row['case_id']
        for name in ['effective_plan_config.json','config.yaml']:
            p=case/name
            if p.exists():copy(p,target/'example_configs'/model/name)
    archive.append(dict(run=str(source.relative_to(ROOT)),count=count,episodes_sha256=hashlib.sha256((source/'episodes.jsonl').read_bytes()).hexdigest()))
# Preserve engineer preflights and their failure records, compact JSON only.
for name in ['v2_preflight_dino_v1','v2_preflight_jepa_v1','v2_preflight_jepa_v2','v2_preflight_jepa_v3']:
    base=ROOT/'runs/week5_dino'/name
    for p in base.glob('repeat*/*.json*'):copy(p,REPO/p.relative_to(ROOT))
base=ROOT/'runs/week5_lewm/serial_v1/preflight'
for p in base.glob('*.json*'):copy(p,REPO/p.relative_to(ROOT))
for folder in ['runs/week5_dino/budget_v2_v1','runs/week5_lewm/budget_v1']:
    base=ROOT/folder
    for p in base.glob('*.json'):copy(p,REPO/p.relative_to(ROOT))
    for p in (base/'report').glob('*'):
        if p.is_file() and p.suffix in ['.json','.csv','.md']:copy(p,REPO/p.relative_to(ROOT))

files=[]
for base in [ROOT/'runs/week5_dino',ROOT/'runs/week5_lewm',ROOT/'runs/week5_jepa']:
    base=base.resolve()
    for p in base.rglob('*'):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(base)
        if any(part in ['report','figures','_failed_attempts'] or 'preflight' in part for part in rel.parts):continue
        if p.suffix.lower() not in ['.mp4','.gif','.png','.pdf','.jpg','.jpeg','.pkl','.log']:continue
        if base not in p.resolve().parents:continue
        if p.suffix=='.log' and 'Traceback (most recent call last)' in p.read_text(errors='replace'):continue
        files.append(dict(path=str(p),bytes=p.stat().st_size))
report=REPO/'reports/w5_final'
(report/'archive_checks.json').write_text(json.dumps(archive,indent=2)+'\n')
(report/'cleanup_inventory.json').write_text(json.dumps(dict(file_count=len(files),bytes=sum(x['bytes'] for x in files),files=files,
    preserved='All weights/data/NPZ trajectories, numeric metrics/configs/report figures, preflights and failed-attempt logs'),indent=2)+'\n')
print('Archived',len(runs),'run directories;',sum(x['count'] for x in archive),'valid records (DINO v1 already archived separately)')
print('Cleanup candidates',len(files),'files;',round(sum(x['bytes'] for x in files)/1024**2,2),'MiB')
