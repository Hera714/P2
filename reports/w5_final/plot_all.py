"""W5 observed data only. Separate timing protocols; no cross-model speed ranking."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment=None

root=Path(__file__).parent;data=json.loads((root/'metrics.json').read_text())
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':10,
                     'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def export(fig,name):
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig,json_out=str(root/(name+'.alignment.json')),overlay_svg=str(root/(name+'.alignment.svg')),strict=True)
    else:
        print('Rendering only: optional alignment audit helper unavailable; no QA claim for this rerender')
    fig.savefig(root/(name+'.pdf'));fig.savefig(root/(name+'.svg'));fig.savefig(root/(name+'.png'),dpi=300)
    plt.close(fig)

for family,label,models,source in [('dino','DINO-WM',['official','trained'],'20 windows from 7 source episodes'),
                                   ('lewm','LeWM',['lewm_official','lewm_trained'],'20 source episodes')]:
    for field,xlabel,suffix in [('mean_time','Mean cumulative planning time per case (s)','seconds'),
                               ('mean_rollout_calls','Mean candidate-rollout batch calls per case','calls')]:
        fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');allrows=[]
        for model,color,marker in zip(models,['#28699A','#B95C32'],['o','s']):
            rows=[next(r for r in data[f'{family}_budget_{budget}'] if r['model']==model) for budget in [10,30,60]];allrows+=rows
            ax.errorbar([r[field] for r in rows],[100*r['success_rate'] for r in rows],
                yerr=[[100*(r['success_rate']-r['cluster_ci'][0]) for r in rows],
                      [100*(r['cluster_ci'][1]-r['success_rate']) for r in rows]],fmt=marker,color=color,capsize=3,markersize=5,elinewidth=1)
            for budget,r in zip([10,30,60],rows):
                offset=(-24,-3) if family=='dino' and model=='trained' and budget==30 and suffix=='calls' else (12,-3)
                ax.annotate(str(budget),(r[field],100*r['success_rate']),xytext=offset,textcoords='offset points',fontsize=9,color=color)
        ax.set(xlabel=xlabel,ylabel='Success rate (%)',title=label+' CEM budget comparison',ylim=(-2,104),xlim=(0,max(r[field] for r in allrows)*1.25))
        fig.get_layout_engine().set(rect=(0,.25,1,.75))
        fig.text(.14,.125,'Official weights',color='#28699A',fontsize=9)
        fig.text(.48,.125,'Self-trained weights',color='#B95C32',fontsize=9)
        fig.text(.5,.045,source+' x 3 planner seeds; labels: iteration limit.\n95% source-episode cluster CI; timing scope differs between model families.',ha='center',fontsize=8)
        export(fig,f'{family}_budget_{suffix}')
    fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained')
    for model,color,marker,offset in zip(models,['#28699A','#B95C32'],['o','s'],[-.08,.08]):
        rows=[next(r for r in data[f'{family}_{split}'] if r['model']==model) for split in ['smoke','validation','formal']]
        ax.errorbar([i+offset for i in range(3)],[r['success_rate']*100 for r in rows],
            yerr=[[100*(r['success_rate']-r['cluster_ci'][0]) for r in rows],[100*(r['cluster_ci'][1]-r['success_rate']) for r in rows]],
            fmt=marker,color=color,capsize=3,markersize=5)
    ax.set(xticks=[0,1,2],xticklabels=['Smoke (20)','Validation (50)','Formal (100)'],ylabel='Success rate (%)',
           ylim=(-2,104),xlim=(-.4,2.4),title=label+' paired evaluation stages')
    fig.get_layout_engine().set(rect=(0,.25,1,.75))
    fig.text(.14,.125,'Official weights',color='#28699A',fontsize=9);fig.text(.48,.125,'Self-trained weights',color='#B95C32',fontsize=9)
    note='7 source trajectories per stage; correlated windows' if family=='dino' else 'Disjoint source episodes per stage; training-source evaluation'
    fig.text(.5,.045,note+'.\n95% source-episode cluster bootstrap CI; separate case cohorts, not a learning curve.',ha='center',fontsize=8)
    export(fig,f'{family}_stages')

ref=[('DINO-WM official',data['dino_smoke'][0]),('DINO-WM self-trained',data['dino_smoke'][1]),
     ('LeWM official',data['lewm_common20'][0]),('LeWM self-trained',data['lewm_common20'][1]),('JEPA-WM official',data['jepa_common20'][0])]
fig,ax=plt.subplots(figsize=(7.4,4.8),layout='constrained')
for i,(name,r) in enumerate(ref):
    color='#B95C32' if 'self-trained' in name else '#28699A'
    if name.startswith('JEPA'):color='#577F67'
    ax.errorbar(100*r['success_rate'],4-i,xerr=[[100*(r['success_rate']-r['cluster_ci'][0])],[100*(r['cluster_ci'][1]-r['success_rate'])]],fmt='o',color=color,capsize=3)
ax.set(yticks=list(range(5)),yticklabels=[name for name,r in reversed(ref)],xlabel='Success rate (%)',xlim=(-3,104),ylim=(-.5,4.5),
       title='Same-source task reference: protocols differ')
fig.get_layout_engine().set(rect=(0,.18,1,.82))
fig.text(.5,.035,'20 windows from 7 source episodes; 95% source-episode cluster CI.\nReset, planning, decoding and stopping differences prevent a strict model ranking.',ha='center',fontsize=8)
export(fig,'common20_reference')
