"""Single-panel W7 report figures from audited source tables; no synthetic data."""
import argparse,csv,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DISPLAY={'dino_official':'DINO-WM official','dino_trained':'DINO-WM trained 9k','dino_cov30':'DINO-WM coverage 30%','dino_cov100':'DINO-WM coverage 100%',
         'lewm_official':'LeWM official','lewm_trained':'LeWM trained 9.5k'}
CONDITIONS={'id':'ID','ood':'Initial tail','appearance':'Appearance','execution':'Execution noise'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--qa-tools',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.qa_tools));from audit_panel_alignment import require_matplotlib_panel_alignment
    root=a.root;source=root/'reports/week7';out=root/'figures/week7';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    figures=[]
    def save(fig,name,inputs,contract,exclude=()):
        fig.canvas.draw();require_matplotlib_panel_alignment(fig,json_out=out/(name+'.alignment.json'),exclude_axes=exclude,strict=True)
        fig.savefig(f'{out}/{name}.png',dpi=600,bbox_inches='tight',facecolor='white')
        fig.savefig(f'{out}/{name}.pdf',bbox_inches='tight',facecolor='white')
        fig.savefig(f'{out}/{name}.svg',bbox_inches='tight',facecolor='white')
        plt.close(fig)
        (out/(name+'.source.json')).write_text(json.dumps(dict(inputs={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            contract=contract,exclusions='No source rows omitted; unmeasured matrix cells explicitly masked',backend='Python/matplotlib'),indent=2)+'\n')
        figures.append(name)
        for script,args in [('audit_pdf_text.py',[]),('audit_figure_collisions.py',['--json-out',str(out/(name+'.collision-audit.json')),'--overlay-pdf',str(out/(name+'.collision-audit.pdf'))])]:
            result=subprocess.run([sys.executable,str(a.qa_tools/script),str(out/(name+'.pdf')),*args],text=True,capture_output=True)
            (out/(name+'.'+script+'.log')).write_text(result.stdout+result.stderr)
            if result.returncode:raise RuntimeError(f'Figure audit failed: {name}/{script}; repair before delivery')
    audit=source/'coverage_source_audit.json'
    if audit.exists():
        data=json.loads(audit.read_text())['rows'];fig,ax=plt.subplots(figsize=(3.5,2.8),layout='constrained')
        ax.bar([r['coverage']+'%' for r in data],[r['occupied_xy_angle_cells'] for r in data],color=['#a7b6c2','#477b9e'],width=.55)
        ax.set(xlabel='Permitted training source pool',ylabel='Occupied initial-pose cells',ylim=(0,128))
        save(fig,'coverage_source_support',[audit],dict(question='Does grouped subsampling remove measured initial configuration support?',
            evidence='Observed occupied cells on fixed train100 x/y quartiles x8 angle bins; deterministic counts, no sampling CI',
            interpretation='Group removal reduces this measured initial support; full-trajectory state exclusion is not established',archetype='quantitative grid',physical_size_inches=[3.5,2.8]))
    table=source/'ood_table.csv';effects=source/'paired_effects.csv'
    rows=list(csv.DictReader(table.open())) if table.exists() else []
    for backend in ['dino','lewm']:
        selected=[r for r in rows if r['backend']==backend]
        if not selected:continue
        models=sorted(set(r['model'] for r in selected));conditions=['id','ood','appearance','execution']
        values=np.full((len(models),4),np.nan)
        for r in selected:values[models.index(r['model']),conditions.index(r['condition'])]=float(r['success_rate'])
        fig,ax=plt.subplots(figsize=(7.2,max(2.5,.43*len(models)+1.2)),layout='constrained')
        cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#dedede')
        image=ax.imshow(np.ma.masked_invalid(values),vmin=0,vmax=1,cmap=cmap,aspect='auto')
        ax.set_xticks(range(4),[CONDITIONS[c] for c in conditions]);ax.set_yticks(range(len(models)),[DISPLAY[m] for m in models]);ax.tick_params(length=0)
        cb=fig.colorbar(image,ax=ax,shrink=.85);cb.set_label('Success rate')
        save(fig,'ood_heatmap_'+backend,[table],dict(question='How does the frozen intervention change native planning success?',
            evidence='60 paired cases from30 source-proxy groups per measured cell; uncertainty in companion paired effects plot and table',
            interpretation='Within-backend condition comparison; gray=not measured; not a cross-paper model ranking',archetype='quantitative grid'),exclude=[cb.ax])
        es=[r for r in csv.DictReader(effects.open()) if r['backend']==backend]
        fig,ax=plt.subplots(figsize=(7.2,max(3.0,.34*len(es)+1.0)),layout='constrained')
        means=np.array([float(r['id_minus_intervention']) for r in es]);lo=np.array([float(r['ci_low']) for r in es]);hi=np.array([float(r['ci_high']) for r in es]);y=np.arange(len(es))
        ax.axvline(0,color='#8a8a8a',linewidth=.7,zorder=0)
        ax.errorbar(means,y,xerr=np.vstack([means-lo,hi-means]),fmt='o',color='#477b9e',markersize=4,capsize=2,linewidth=1)
        ax.set_yticks(y,[DISPLAY[r['model']]+' / '+CONDITIONS[r['condition']] for r in es]);ax.invert_yaxis()
        ax.set_xlabel('Success drop (ID − intervention), 95% group-bootstrap interval')
        save(fig,'paired_success_drop_'+backend,[effects],dict(question='Is the paired intervention effect distinguishable from zero under grouped uncertainty?',
            evidence='4000 bootstrap replicates over30 initial-pose proxy groups; both windows per group retained',
            interpretation='Positive=lower intervention success; interval crossing zero=uncertain; no causal mechanism implied',archetype='quantitative grid'))
    (out/'figure_manifest.json').write_text(json.dumps(dict(figures=figures,automated_audits='passed for exported files',human_visual_inspection='required before final delivery'),indent=2)+'\n')
    print('W7_FIGURES_RENDERED',figures)
if __name__=='__main__':main()
