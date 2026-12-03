"""Stage only manifest-listed W6 core evidence in the existing P2 checkout."""
import argparse,json,shutil,subprocess
from pathlib import Path
ROOT=Path('/autodl-fs/data/data/IN-WM');REPO=Path('/root/P2')

def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,text=True).strip()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    manifest=json.loads((ROOT/'reports/week6/delivery_manifest.json').read_text())
    names=list(manifest['files'])+['reports/week6/delivery_manifest.json']
    if args.refresh:
        assert not git('diff','--name-only'),'Unstaged user changes present'
        staged=set(filter(None,git('diff','--cached','--name-only','-z').split('\0')))
        assert staged<=set(names+['README.md','configs/experiment_registry.yaml']),'Foreign staged changes present'
    else:assert not git('status','--porcelain'),'Checkout must be clean before archival'
    for name in names:
        src=ROOT/name;dest=REPO/name
        assert src.is_file() and dest.resolve().is_relative_to(REPO.resolve())
        assert src.suffix.lower() not in ['.pth','.pt','.ckpt','.h5','.zst','.mp4','.gif','.zip','.gz']
        assert src.stat().st_size<5*1024*1024
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    readme=REPO/'README.md'
    section='''

## W6：预测与规划的局部诊断

本轮旨在解释模型对未来的预测与真实执行在哪里不一致。两模型各官方/自训权重完成30窗口/10来源的1/5/10/20步固定动作预测，80条W5闭环轨迹重放匹配；可达参考动作对照分别定位了局部预测代价排序错误和已知候选搜索差距。Probe自身误差明显，物理细节与整条episode的唯一根因仍有限制，不作跨latent数值排名。

[完整报告](reports/week6/README.md)按目的、方法、结果和结论组织；[Gate逐项核验](reports/week6/gate_g6_checklist.json)、[数据审计](reports/w6_data_audit.md)、[研究取舍](docs/w6_research_questions.md)、[运行手册](week6_rollout/RUNBOOK.md)和[核心指标](reports/rollout_horizon.csv)可独立复核。原始权重、数据与大缓存留服务器，Git只保存核心数值、轻量Probe、配置、代码和18组图。
'''
    if not args.refresh:
        assert '## W6：预测与规划的局部诊断' not in readme.read_text()
        readme.write_text(readme.read_text().rstrip()+section,encoding='utf-8')
    registry=REPO/'configs/experiment_registry.yaml'
    if not args.refresh:
        assert '\nw6_dynamics:' not in registry.read_text()
        registry.write_text(registry.read_text().rstrip()+'''
w6_dynamics:
  status: completed_individual_local_G6_diagnostics_not_exclusive_causality
  report: reports/week6/README.md
  gate: reports/week6/gate_g6_checklist.json
  models: [DINO-WM, LeWM]
  trained_best_steps: {dino: 9000, lewm: 9500}
  training_update_budget: 10000
  paired_rollout_windows: 30
  rollout_source_episodes: 10
  horizons: [1, 5, 10, 20]
  verified_closed_loop_runs: 80
  probe_metric_rows: 208
  strict_cross_model_ranking: false
''',encoding='utf-8')
    subprocess.run(['git','add','-f','--',*names,'README.md','configs/experiment_registry.yaml'],cwd=REPO,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=REPO,check=True)
    print('Staged W6 core files:',len(names),'plus README/registry; no commit/push yet')

if __name__=='__main__':main()
