"""W6 quantitative figures: horizon growth and prediction/replay evidence.

Contract: latent drift is within-representation evidence, physical curves include
the real-encoding probe error; no cross-model mechanism ranking. Quantitative grid,
183-mm export, 8-pt text, source-episode bootstrap, editable PDF/SVG plus PNG.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--audit-dir',required=True);a=p.parse_args()
    root=Path(a.root);sys.path.insert(0,a.audit_dir)
    from audit_panel_alignment import require_matplotlib_panel_alignment
    report=root/'reports/week6';figdir=root/'figures';figdir.mkdir(exist_ok=True)
    rows=list(csv.DictReader((report/'rollout_horizon.csv').open()))
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    colors={'official':'#4477AA','trained':'#CC6677'}
    def save(fig,name):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig,json_out=figdir/(name+'.alignment.json'),strict=True)
        fig.savefig(figdir/(name+'.pdf'))
        fig.savefig(figdir/(name+'.svg'))
        fig.savefig(figdir/(name+'.png'),dpi=600)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.8));fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.72,wspace=.6)
    for ax,backend,key,title in zip(axes,['dino','dino','lewm'],['visual','proprio','embedding'],['DINO-WM: visual','DINO-WM: proprio','LeWM: embedding']):
        for model in ['official','trained']:
            for mode,style in [('free','-'),('teacher_forced_one_step','--')]:
                r=[v for v in rows if v['backend']==backend and v['model']==model and v['mode']==mode and v['metric']=='latent_standardized_mse_'+key]
                h=[int(v['horizon']) for v in r];y=np.array([float(v['mean']) for v in r])
                ax.plot(h,y,style,marker='o',ms=3,color=colors[model],label=model.title()+(' free' if mode=='free' else ' teacher-forced'))
                ax.fill_between(h,[float(v['ci_low']) for v in r],[float(v['ci_high']) for v in r],color=colors[model],alpha=.1)
        ax.set(title=title,xlabel='Model steps',xticks=[1,5,10,20],ylim=(0,None))
    axes[0].set_ylabel('Train-standardized latent MSE')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,bbox_to_anchor=(.5,1))
    save(fig,'rollout_error_vs_horizon')
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.8));fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.73,wspace=.6)
    for ax,(backend,model,cid,title) in zip(axes,[('dino','trained','validation_000','DINO trained: val_000'),('dino','official','validation_006','DINO official: val_006'),('lewm','official','smoke_010','LeWM official: smoke_010')]):
        values=json.loads((report/f'{backend}_ranking_diagnostic.json').read_text())
        r=next(v for v in values if v['predicting_model']==model and v['case_id']==cid)
        assert r['source_model']==model
        x=np.arange(2);width=.32
        ax.bar(x-width/2,[r['candidates'][k]['predicted_native_cost'] for k in ['selected','reference']],width,color='#4477AA',label='Model predicted')
        ax.bar(x+width/2,[r['candidates'][k]['realized_native_cost'] for k in ['selected','reference']],width,color='#999999',label='Realized encoding')
        ax.set_xticks(x,['Executed','Reachable\nreference']);ax.set_title(title,fontsize=8);ax.set_ylim(0,None)
    axes[0].set_ylabel('Native goal cost (within panel)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,bbox_to_anchor=(.5,.97))
    save(fig,'candidate_cost_diagnostic')
    for backend in ['dino','lewm']:
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.8));fig.subplots_adjust(left=.1,right=.97,bottom=.22,top=.73,wspace=.4)
        for ax,metric,title in zip(axes,['object_position','object_angle_deg'],['Object position (environment units)','Object angle (degrees)']):
            for model in ['official','trained']:
                for mode,style in [('free','-'),('real_encoding',':')]:
                    r=[v for v in rows if v['backend']==backend and v['model']==model and v['mode']==mode and v['metric']==metric]
                    ax.plot([int(v['horizon']) for v in r],[float(v['mean']) for v in r],style,marker='o',ms=3,color=colors[model],label=model.title()+(' predicted' if mode=='free' else ' real-encoding'))
                    ax.fill_between([int(v['horizon']) for v in r],[float(v['ci_low']) for v in r],[float(v['ci_high']) for v in r],color=colors[model],alpha=.1)
            ax.set(title=title,xlabel='Model steps',ylabel='Probe-derived error',xticks=[1,5,10,20],ylim=(0,None))
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.5,1))
        save(fig,backend+'_physical_probe_error')
    selection=[]
    for backend in ['dino','lewm']:
        folder=report/'failure'/backend
        results=json.loads((folder/'results.json').read_text());pairs={}
        for r in results:pairs.setdefault(r['case_id'],{})[r['model']]=r
        categories={}
        for cid,pair in sorted(pairs.items()):
            category=f'official{int(pair["official"]["success"])}_trained{int(pair["trained"]["success"])}'
            categories.setdefault(category,cid)
        for category,cid in categories.items():
            selection.append(dict(backend=backend,category=category,case_id=cid,rule='lexicographically first case in each paired success category; no error-based selection'))
            for model in ['official','trained']:
                r=pairs[cid][model]
                with np.load(folder/f'{model}_{cid}.npz') as z:
                    fig,axes=plt.subplots(1,2,figsize=(7.2,3.0));fig.subplots_adjust(left=.1,right=.97,bottom=.23,top=.69,wspace=.4)
                    s=z['state'];pred=z['predicted_physical'];enc=z['encoded_physical']
                    axes[0].plot(s[:,2],s[:,3],'-o',color='#228833',ms=3,label='True execution')
                    axes[0].plot(pred[:,2],pred[:,3],'-o',color=colors[model],ms=3,label='Predicted + probe')
                    axes[0].plot(enc[:,2],enc[:,3],':',color='#999999',label='Real encoding + probe')
                    axes[0].set(xlabel='Object x (environment units)',ylabel='Object y (environment units)')
                    axes[0].set_aspect('equal',adjustable='datalim')
                    key='visual' if backend=='dino' else 'embedding'
                    h=np.arange(1,len(z['mse_'+key])+1)
                    axes[1].plot(h,z['mse_'+key],'-o',ms=3,color=colors[model],label='Prediction MSE')
                    axes[1].plot(h,z['persistence_mse_'+key],'--',color='#999999',label='Hold-initial MSE')
                    axes[1].set(xlabel='Model steps',ylabel='Within-model raw latent MSE',ylim=(0,None))
                    handles=[];labels=[]
                    for ax in axes:
                        hh,ll=ax.get_legend_handles_labels();handles+=hh;labels+=ll
                    fig.suptitle(f'{backend.upper()} | {cid} | {model.title()} | success={r["success"]}',fontsize=8,y=.99)
                    fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.94),fontsize=7)
                    save(fig,f'failure_case_{backend}_{category}_{model}')
    (report/'failure_case_selection.json').write_text(json.dumps(selection,indent=2))
    print('Rendered horizon, probe and outcome-stratified case figures')

if __name__=='__main__':main()
