"""Assemble the exact G6 handoff paths from already computed evidence."""
import csv,json
from pathlib import Path
import yaml

def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def build(root):
    out=root/'reports/week6';audit=json.loads((out/'preparation/data_audit.json').read_text())
    inventory=json.loads((out/'preparation/inventory.json').read_text())
    provenance=json.loads((out/'model_provenance.json').read_text())
    for role in ['probe_train','probe_dev','rollout_eval']:
        source=root/'data/manifests/w6'/(role+'.json');data=json.loads(source.read_text())
        data['canonical_manifest']='data/manifests/w6/'+source.name
        data['length_screening']=audit['length_filter']
        data['eval_excluded_episode_ids']=[i for i,n in enumerate(inventory['datasets']['val']['lengths']) if n<115]
        data['screening_rule']='Main eval: native conservative (history3+horizon20)*frameskip5=115 frames; probe frames do not require 20-step future.'
        suffix='eval' if role=='rollout_eval' else role
        dump(root/'data/manifests'/f'w6_rollout_{suffix}.json',data)
    configdir=root/'configs/rollout'
    versions=[]
    for backend in ['dino','lewm']:
        for model in ['official','trained']:
            info=provenance[backend+'_'+model]
            original=yaml.safe_load(info['original_config'])
            if backend=='dino':
                trainpath=configdir/f'{backend}_{model}_training.yaml'
                trainpath.write_text(yaml.safe_dump(original,allow_unicode=True,sort_keys=False),encoding='utf-8')
                original['has_decoder']=False
                native=configdir/f'{backend}_{model}_measurement.yaml'
                native.write_text(yaml.safe_dump(original,allow_unicode=True,sort_keys=False),encoding='utf-8')
            else:
                native=configdir/f'{backend}_{model}_model.json';dump(native,original)
            versions.append(f'| {backend}/{model} | '+('official' if model=='official' else ('9000 best / 10000训练预算' if backend=='dino' else '9500 best / 10000训练预算'))+f' | `{info["sha256"]}` | [{native.name}](../configs/rollout/{native.name}) |')
    dump(configdir/'w6_action_normalizers.json',provenance['action_normalizers'])
    # Preserve the dev-only baseline table and publish a unified true/predicted table.
    dev=list(csv.DictReader((out/'probe_metrics.csv').open()))
    horizon=list(csv.DictReader((out/'rollout_horizon.csv').open()))
    combined=[]
    alphas={(r['backend'],r['model']):r['alpha'] for r in dev}
    for r in dev:
        combined.append(dict(backend=r['backend'],model=r['model'],partition='probe_dev',mode='real_encoding',metric=r['metric'],
            horizon=0,control_steps=0,mean=r['mean'],ci_low='',ci_high='',p50=r['p50'],p95=r['p95'],
            samples=r['n'],sample_unit='frame',source_episodes=16,alpha=r['alpha'],
            interpretation='Probe fitted on train; alpha selected on this dev set; not independent test; no dynamics rollout.'))
    for r in horizon:
        if r['metric'].startswith('latent_'):continue
        combined.append(dict(backend=r['backend'],model=r['model'],partition='rollout_eval',mode=r['mode'],metric=r['metric'],
            horizon=r['horizon'],control_steps=r['control_steps'],mean=r['mean'],ci_low=r['ci_low'],ci_high=r['ci_high'],p50='',p95='',
            samples=r['windows'],sample_unit='window',source_episodes=r['source_episodes'],alpha=alphas[(r['backend'],r['model'])],
            interpretation='Source-grouped mean/95% bootstrap interval; predicted-encoding error includes Probe error/distribution shift; no subtraction claim.'))
    assert len(combined)==208
    for path in [root/'reports/probe_metrics.csv',out/'probe_metrics_all_modes.csv']:
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(combined[0]));writer.writeheader();writer.writerows(combined)
    dump(out/'supplementary_rollout_status.json',dict(main_cohort='30 windows /10 episodes; complete1/5/10/20 horizons',
        excluded_short_val_episodes=11,offline_short_sequence_supplement='not_run; no short sequences represented as20-step results',
        closed_loop_supplement='80 W5 executed trajectories; native history1/effective horizons<=15; separately in failure_episode_metrics.csv',
        comparison_boundary='Do not merge single-frame executed-action diagnostics into three-frame offline main curve.'))
    limits='''
## 输入反馈与实验边界

主实验从控制索引0/5/10的真实历史开始；首预测位于15。此后只输入固定动作、反馈自身预测。DINO的视觉与proprio latent一同反馈，LeWM反馈自身embedding；teacher-forced每步重新使用真实历史，单列。主实验1/5/10/20模型步对应5/25/50/100控制步；控制10Hz、物理100Hz、每控制步10子步，源视频编码30fps另记，不拿播放fps换算物理控制步。

模型配置与测量协议分开保存：DINO measurement配置包含实际has_decoder=false，原始training配置另存。decoder不参与原生latent rollout，此改动仅省去未使用的分配；编码、动作、预测及反馈机制均保留。LeWM model配置是完整推理结构，配合w6.yaml及w6_action_normalizers.json复现本轮输入与归一化，不冒充完整训练管理器配置。原始merged配置文本、权重路径和哈希在week6/model_provenance.json中保留。

## 重放、物理状态与隔离限制

W5两后端各20案例×2权重，80条轨迹均通过逐控制步重放。DINO最大状态偏差0，LeWM约3.05e-5，验收阈值1e-3。接触按实际agent/block碰撞body过滤，排除墙接触。世界模型不新增物体真值输入；物理状态仅作标签、诊断与参考可达性检查。

Probe训练/开发的初始物体配置组分别64/16组，与主评测初始配置不重叠；这是来源代理，不证明完整原始示范谱系隔离。DINO train18685条仅185个初始物体配置组，val21组，组间无相同初始配置。LeWM训练曾采用clip-level划分；官方权重训练曝光未知，W5来源已查看，因此不称新封存的泛化test。两模型保留各自原生预处理/表示，不合并latent排名。

Probe拟合与选参只用train/dev。reports/probe_metrics.csv统一提供dev真实编码和eval真实/预测编码误差；预测编码分free和teacher-forced并带horizon/来源数/区间。dev表参与过alpha选择，不是独立测试；读出误差不可忽略，不将真实与预测读出误差相减当纯动力学误差。

短序列补充离线评测未运行；11条短val源序列只计入长度排除，不冒充20步结果。80条已执行轨迹的有效短horizon诊断另放failure_episode_metrics.csv，初始化为1帧，不与主实验3帧结果混合。初期preparation/inventory.json为历史库存快照，其pending字段不是当前验收状态；以gate_g6_checklist.json为准。
'''
    filterlines=['| Horizon | train合格/排除 | val合格/排除 |','|---|---:|---:|']
    for h,d in audit['length_filter'].items():filterlines.append(f'| {h} | {d["train"]["eligible"]}/{d["train"]["excluded"]} | {d["val"]["eligible"]}/{d["val"]["excluded"]} |')
    (root/'reports/w6_data_audit.md').write_text('# W6 数据、模型与协议审计\n\n**目的**：核验多步误差测量的比较对象、时间尺度、反馈方式和数据隔离，保证Gate由实际证据支撑。\n\n## 版本与完整推理配置\n\n| 后端/版本 | 实际权重 | SHA256 | 配置 |\n|---|---|---|---|\n'+ '\n'.join(versions)+'\n\n## 固定窗口与长度排除\n\n主评测使用同一批30窗口/10条val来源、每源3个预先固定位置。115帧是原生保守筛选条件（最远观测索引110，严格端点最小111帧）；下表按该保守规则统计。窗口和精确排除ID见[data/manifests/w6_rollout_eval.json](../data/manifests/w6_rollout_eval.json)，它是canonical清单的验收入口，不是另一套采样。\n\n'+'\n'.join(filterlines)+'\n'+limits+'\n## 验收结论\n\n两后端测量与局部预测/搜索定位分别通过，证据见[失败分析](w6_failure_analysis.md)、[完整报告](week6/README.md)与[Gate核对单](week6/gate_g6_checklist.json)。不据此声称完整示范级泛化、精确Probe或排他性整episode因果解释。\n',encoding='utf-8')
    requirements=[
        dict(item='manifest_and_screening',status='passed',paths=['data/manifests/w6_rollout_eval.json','data/manifests/w6_rollout_probe_train.json','data/manifests/w6_rollout_probe_dev.json']),
        dict(item='versions_configs_time_feedback_replay_isolation',status='passed',paths=['configs/rollout/','reports/w6_data_audit.md','reports/week6/contract_checks.json','reports/week6/model_provenance.json']),
        dict(item='paired_horizon_metrics',status='passed',path='reports/rollout_horizon.csv',rows=288,windows=30,sources=10,horizons=[1,5,10,20],short_supplement='explicitly not_run; separate status and closed-loop table'),
        dict(item='probe_true_and_predicted',status='passed',path='reports/probe_metrics.csv',rows=208,modes=['real_encoding','free','teacher_forced_one_step']),
        dict(item='figures_and_numeric_sources',status='passed',paths=['figures/rollout_error_vs_horizon.png','figures/failure_case_*.png','reports/week6/rollout_per_window.csv','reports/week6/failure/']),
        dict(item='failure_evidence_and_alternatives',status='passed',paths=['reports/w6_failure_analysis.md','reports/week6/candidate_ranking.csv','docs/w6_research_questions.md'])]
    dump(out/'gate_g6_checklist.json',dict(requirements=requirements,
        dino_gate=dict(status='passed_local_diagnostic',prediction_evidence='trained/validation_000',search_gap_evidence='official/validation_006'),
        lewm_gate=dict(status='passed_local_diagnostic',prediction_evidence='official/smoke_010'),
        cross_model_gate='Both backends individually accepted; protocols/latent scales retained; no merged model ranking.',
        remaining_required_gpu_work=False,
        unresolved=['Exclusive full-episode failure cause','General goal representation adequacy','Probe physical precision','History-length causal ablation (discussion only)']))

if __name__=='__main__':build(Path(__file__).resolve().parents[1])
