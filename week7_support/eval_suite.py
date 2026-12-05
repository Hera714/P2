"""Resumable serial W7 evaluation. Never silently skip failed or difficult tasks."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True)
    p.add_argument('--stage',choices=['preflight','formal'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--models',nargs='+',help='DINO model subset for preflight/explicit staged execution')
    a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'suite.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=ROOT/'configs/ood/w7_protocol_v1.json';spec=json.loads(protocol.read_text());split='dev' if a.stage=='preflight' else 'formal'
    cases=json.loads((ROOT/f'splits/w7_{split}_tasks.json').read_text())['cases']
    if a.stage=='preflight':cases=cases[:1]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',WANDB_MODE='disabled',
        DATASET_DIR=str(ROOT/'data'),STABLEWM_HOME=str(ROOT/'lewm_storage'),MUJOCO_GL='egl',SDL_VIDEODRIVER='dummy',
        PYTHONPATH=(str(ROOT/'external/dino_wm')+':' if a.backend=='dino' else '')+str(ROOT))
    if a.backend=='dino':env['LD_LIBRARY_PATH']='/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu'
    if a.backend=='lewm':
        tasks=[(condition,None) for condition in ['id','ood','appearance','execution']]
    else:
        versions=a.models or ['official','trained','cov30','cov100']
        tasks=[(condition,version) for version in versions for condition in (['id','ood','appearance','execution'] if version in ['official','trained'] else ['id','ood'])]
        base=ROOT/'runs/week7/model_registry';(base/'outputs').mkdir(parents=True,exist_ok=True)
        for label in versions:
            target=(ROOT/'runs/reproduction/dino_pair_v1/models/outputs'/label) if label in ['official','trained'] else ROOT/'runs/week7/coverage_v1'/label
            link=base/'outputs'/label
            if not link.exists():link.symlink_to(target,target_is_directory=True)
            checkpoint=target/'checkpoints'/('model_best.pth' if label=='trained' else 'model_latest.pth')
            assert checkpoint.exists(),checkpoint
            if label.startswith('cov'):assert (target/'COMPLETE').exists(),'Wait for full 10000 updates'
        provenance={label:dict(checkpoint=str((base/'outputs'/label/'checkpoints'/('model_best.pth' if label=='trained' else 'model_latest.pth')).resolve()),
            sha256=sha(base/'outputs'/label/'checkpoints'/('model_best.pth' if label=='trained' else 'model_latest.pth')),
            config_sha256=sha(base/'outputs'/label/'hydra.yaml')) for label in versions}
        (out/'models.json').write_text(json.dumps(provenance,indent=2)+'\n')
    status=dict(backend=a.backend,stage=a.stage,protocol_sha256=sha(protocol),started_unix=time.time(),phase='running',completed=0)
    def save(): (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    for ti,(condition,label) in enumerate(tasks,1):
        if a.backend=='lewm':
            work=out/condition
            if (work/'COMPLETE').exists():continue
            # A failed partial run is retained; retry in a numbered attempt directory.
            attempts=sorted(work.parent.glob(work.name+'_retry*'))
            if any((attempt/'COMPLETE').exists() for attempt in attempts):continue
            if work.exists() and any(work.iterdir()):work=work.with_name(work.name+'_retry'+str(len(attempts)+1))
            manifest=ROOT/f'splits/w7_lewm_{split}_{condition}.json';data=ROOT/f'runs/week7/task_inputs/lewm_{split}_{condition}.h5'
            cmd=[sys.executable,'-u',str(ROOT/'week7_support/lewm_eval.py'),'--manifest',str(manifest),'--case-dataset',str(data),
                '--model','both','--iterations','30','--eval-budget','75','--output',str(work)]
            if a.stage=='preflight':cmd+=['--limit','1']
            print(f'[{ti}/{len(tasks)}] START LeWM {condition}',flush=True)
            log=out/(condition+'.console.log')
            with log.open('a') as f:rc=subprocess.call(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'LeWM {condition} failed; retained {log}')
            rows=[json.loads(s) for s in (work/'episodes.jsonl').read_text().splitlines()]
            assert len(rows)==2*len(cases) and all(r['success'] is not None for r in rows)
            (work/'COMPLETE').write_text('All paired cases completed\n')
        else:
            for ci,c in enumerate(cases,1):
                work=out/label/condition/c['case_id'];work.mkdir(parents=True,exist_ok=True)
                if (work/'COMPLETE').exists():continue
                c=dict(c,condition=condition,goal_offset_steps=25)
                env['W5_CASE_JSON']=json.dumps(c)
                cmd=[sys.executable,'-u',str(ROOT/'week7_support/dino_worker.py'),f'ckpt_base_path={base}',f'model_name={label}',
                    'model_epoch='+('best' if label=='trained' else 'latest'),'n_evals=1','goal_source=dset','planner.max_iter=3',
                    'planner.sub_planner.num_samples=300','planner.sub_planner.topk=30','planner.sub_planner.opt_steps=30',
                    'hydra.job.chdir=true',f'hydra.run.dir={work}']
                print(f'[{ti}/{len(tasks)}][{ci}/{len(cases)}] START DINO {label} {condition} {c["case_id"]}',flush=True)
                start=time.monotonic()
                with (work/'console.log').open('a') as f:rc=subprocess.call(cmd,cwd=ROOT/'external/dino_wm',env=env,stdout=f,stderr=subprocess.STDOUT)
                if rc:raise RuntimeError(f'DINO failed; retained {work}/console.log')
                row=dict(c,model='dino_'+label,wall_seconds=time.monotonic()-start,status='complete')
                for name in ['result.json','counters.json']:row.update(json.loads((work/name).read_text()))
                assert row['success'] is not None
                (work/'episode_record.json').write_text(json.dumps(row,indent=2)+'\n')
                (work/'COMPLETE').write_text('Native planning and final evaluation complete\n')
                print(f'DONE success={row["success"]} seconds={row["wall_seconds"]:.1f}',flush=True)
        status['completed']+=1;save()
    records=[]
    if a.backend=='lewm':
        for f in sorted(out.glob('*/episodes.jsonl')):
            if not (f.parent/'COMPLETE').exists():continue
            for line in f.read_text().splitlines():
                r=json.loads(line);r['artifact_dir']=str(f.parent/r['model'].replace('lewm_','')/r['case_id']);records.append(r)
    else:
        records=[json.loads(f.read_text()) for f in sorted(out.glob('*/*/*/episode_record.json'))]
    (out/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    status.update(phase='complete',episodes=len(records),finished_unix=time.time());save()
    (out/'COMPLETE').write_text('W7 '+a.backend+' '+a.stage+' complete\n')
    print('W7_EVAL_COMPLETE',a.backend,a.stage,len(records),flush=True)
if __name__=='__main__':main()
