"""Rebuild metrics on CPU after compaction and compare to pushed evidence."""
import csv,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')

def main():
    out=ROOT/'reports/week6';receipt=json.loads((out/'cleanup_result.json').read_text())
    assert len(receipt['compacted'])==60 and len(receipt['removed'])==4
    for row in receipt['compacted']:
        with np.load(row['path']) as z:
            assert str(z['cache_kind'])=='compact_visual_metrics_v1'
            assert all(k in z for k in ['features','free_features','teacher_features','state','mse_free_visual','standardized_mse_teacher_visual'])
            assert z['mse_free_visual'].shape==(20,)
    assert all(not Path(row['path']).exists() for row in receipt['removed'])
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    comparisons={}
    with tempfile.TemporaryDirectory(prefix='w6_compact_verify_',dir='/tmp') as temp:
        subprocess.run(['/root/envs/lewm/bin/python',str(ROOT/'week6_rollout/analyze.py'),
            '--input',str(ROOT/'runs/week6_rollout/extraction_v1'),'--output',temp],env=env,check=True)
        for name in ['rollout_horizon.csv','probe_metrics.csv','rollout_per_window.csv']:
            before=list(csv.DictReader((out/name).open()));after=list(csv.DictReader((Path(temp)/name).open()))
            assert len(before)==len(after)
            maximum=0
            for x,y in zip(before,after):
                assert x.keys()==y.keys()
                for key in x:
                    if x[key]==y[key]:continue
                    try:u,v=float(x[key]),float(y[key])
                    except ValueError:raise AssertionError((name,key,x[key],y[key]))
                    assert np.isclose(u,v,rtol=1e-9,atol=1e-10),(name,key,u,v)
                    maximum=max(maximum,abs(u-v))
            comparisons[name]=dict(rows=len(before),max_absolute_numeric_difference=maximum)
    # Verify all core handoff files still match the pushed manifest.
    subprocess.run(['/root/envs/lewm/bin/python',str(ROOT/'week6_rollout/verify_delivery.py')],env=env,check=True)
    receipt['post_cleanup_metric_reproduction']=comparisons
    receipt['retained']='All world-model weights/data/W5 trajectories, W6 pooled features, every-step metrics, native configs, probes, physical trajectories, contact records, figures and historical tensor checks.'
    (out/'cleanup_result.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(bytes_freed=receipt['bytes_freed'],comparison=comparisons),indent=2),flush=True)

if __name__=='__main__':main()
