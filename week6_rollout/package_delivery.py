"""Package core W6 evidence only; no dataset, video or world-model checkpoint."""
import hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=[]
for folder in ['week6_rollout','reports/week6','data/manifests/w6','configs/rollout']:
    for p in (ROOT/folder).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name.startswith('qa_contact_'):continue
        if folder=='week6_rollout' and p.suffix not in ['.py','.md']:continue
        if p.name=='delivery_manifest.json':continue
        files.append(p)
for p in (ROOT/'figures').iterdir():
    if p.is_file():files.append(p)
files.extend((ROOT/'data/manifests').glob('w6_rollout_*.json'))
for name in ['docs/w6_status.md','docs/w6_prediction_metrics.md','docs/w6_research_questions.md','docs/experiment_reporting.md','reports/rollout_horizon.csv',
             'reports/probe_metrics.csv','reports/w6_data_audit.md','reports/w6_failure_analysis.md','项目二_Overview.md']:
    files.append(ROOT/name)
# Publish consistent UTF-8/LF text. This changes no CSV values or SVG geometry.
for p in sorted(set(files)):
    if p.suffix.lower() in ['.py','.md','.json','.csv','.yaml','.yml','.svg']:
        text=p.read_text(encoding='utf-8')
        normalized='\n'.join(line.rstrip(' \t') for line in text.splitlines()).rstrip('\n')+'\n'
        p.write_bytes(normalized.encode('utf-8'))
records={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(set(files))}
manifest=ROOT/'reports/week6/delivery_manifest.json'
manifest.write_bytes((json.dumps(dict(files=records,scope='Core code, frozen cases, configs, numerical diagnostics, probes and figures; excludes world-model weights/data/RGB-latent caches'),indent=2)+'\n').encode('utf-8'))
target=ROOT/'artifacts/w6_core_bundle.tar.gz'
with tarfile.open(target,'w:gz') as tar:
    for name in records:tar.add(ROOT/name,arcname=name,recursive=False)
    tar.add(manifest,arcname=manifest.relative_to(ROOT).as_posix(),recursive=False)
print('Packaged',len(records)+1,'core files;',target.stat().st_size,'bytes')
