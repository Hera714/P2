import argparse,json,subprocess,sys
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--scripts',required=True);a=p.parse_args()
results=[]
for pdf in sorted(Path('figures').glob('*.pdf')):
    if not (pdf.stem.startswith('failure_case_') or pdf.stem in ['rollout_error_vs_horizon','dino_physical_probe_error','lewm_physical_probe_error','candidate_cost_diagnostic']):continue
    collision=pdf.with_suffix('.collision.json')
    c=subprocess.run([sys.executable,str(Path(a.scripts)/'audit_figure_collisions.py'),str(pdf),'--json-out',str(collision)],capture_output=True,text=True)
    t=subprocess.run([sys.executable,str(Path(a.scripts)/'audit_pdf_text.py'),str(pdf),'--json'],capture_output=True,text=True)
    results.append(dict(figure=str(pdf),collision_exit=c.returncode,text_exit=t.returncode,text_audit=json.loads(t.stdout)))
Path('reports/week6/figure_qa.json').write_text(json.dumps(results,indent=2))
print('Figures:',len(results),'collision blockers:',sum(r['collision_exit']!=0 for r in results),'font blockers:',sum(r['text_exit']!=0 for r in results))
if any(r['collision_exit'] or r['text_exit'] for r in results):sys.exit(1)
