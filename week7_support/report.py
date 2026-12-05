"""Core W7 tables and readable evidence-bounded report, including partial status."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path('/autodl-fs/data/data/IN-WM')
def ci(values,groups):
    keys=sorted(set(groups));means=np.array([np.mean([v for v,g in zip(values,groups) if g==k]) for k in keys])
    rng=np.random.default_rng(20261207);boot=means[rng.integers(len(means),size=(4000,len(means)))].mean(1)
    return float(means.mean()),*map(float,np.quantile(boot,[.025,.975]))
def csvsave(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def failure(r):
    if r['success']:return 'success'
    pos=np.asarray(r['final_state'])-np.asarray(r['goal_state']);pusher=np.linalg.norm(pos[:2]);obj=np.linalg.norm(pos[2:4]);angle=r['angle_error_deg']
    # These are descriptive residuals, not exclusive causes of failure.
    if r['position_error']<20 and angle>=20:return 'orientation_residual'
    if r['position_error']>=20 and angle<20:return 'position_residual'
    return 'position_and_orientation_residual'
def main():
    out=ROOT/'reports/week7';out.mkdir(parents=True,exist_ok=True);allrows=[];status={}
    for backend in ['dino','lewm']:
        base=ROOT/f'runs/week7/{backend}/formal_v1';status[backend]='complete' if (base/'COMPLETE').exists() else 'pending_or_running'
        if (base/'episodes.jsonl').exists():
            allrows.extend(dict(json.loads(s),backend=backend) for s in (base/'episodes.jsonl').read_text().splitlines())
    groups=defaultdict(list)
    for r in allrows:groups[(r['backend'],r['model'],r['condition'])].append(r)
    tables=[];failures=[]
    for (backend,model,condition),rows in sorted(groups.items()):
        assert len({r['pair_id'] for r in rows})==len(rows),'Duplicate task records'
        mean,lo,hi=ci([float(r['success']) for r in rows],[r['source_group'] for r in rows]);times=np.array([r['plan_time'] for r in rows])
        tables.append(dict(backend=backend,model=model,condition=condition,n=len(rows),source_groups=len(set(r['source_group'] for r in rows)),successes=sum(r['success'] for r in rows),success_rate=mean,ci_low=lo,ci_high=hi,
            mean_plan_seconds=float(times.mean()),p95_plan_seconds=float(np.quantile(times,.95)),
            mean_control_steps=float(np.mean([r['steps'] for r in rows])),
            mean_joint_position_error=float(np.mean([r['position_error'] for r in rows])),
            mean_object_position_error=float(np.mean([r['object_position_error'] for r in rows])),
            mean_angle_error_deg=float(np.mean([r['angle_error_deg'] for r in rows])),
            mean_mpc_replans=float(np.mean([r['mpc_iterations'] for r in rows])),
            mean_predictor_batches=float(np.mean([r['model_calls'].get('all_predictor_batches',r['model_calls'].get('predict_batches',0)) for r in rows])),
            mean_candidate_sequences=float(np.mean([r['model_calls'].get('candidate_sequences',0) for r in rows])),
            timing_scope=rows[0]['plan_time_scope']))
        for kind in sorted(set(failure(r) for r in rows)):
            count=sum(failure(r)==kind for r in rows);failures.append(dict(backend=backend,model=model,condition=condition,type=kind,count=count,fraction=count/len(rows),causal_mechanism='not identified by terminal residual alone'))
    effects=[]
    for backend,model,_ in groups:
        for condition in ['ood','appearance','execution']:
            key=(backend,model,condition)
            if key not in groups or (backend,model,'id') not in groups:continue
            baseline={r['pair_id']:r for r in groups[(backend,model,'id')]};other={r['pair_id']:r for r in groups[key]}
            assert baseline.keys()==other.keys(),'Unpaired intervention cases'
            mean,lo,hi=ci([float(baseline[k]['success'])-float(other[k]['success']) for k in baseline],[baseline[k]['source_group'] for k in baseline])
            effects.append(dict(backend=backend,model=model,condition=condition,paired_cases=len(baseline),id_minus_intervention=mean,ci_low=lo,ci_high=hi,
                interpretation='decline supported within this protocol' if lo>0 else 'intervention higher within this protocol' if hi<0 else 'uncertain; interval includes zero'))
    # Loop above visits a model once per condition; retain each contrast once.
    effects=list({(r['backend'],r['model'],r['condition']):r for r in effects}.values())
    coverage=[]
    for condition in ['id','ood']:
        low=groups.get(('dino','dino_cov30',condition));full=groups.get(('dino','dino_cov100',condition))
        if not low or not full:continue
        low={r['pair_id']:r for r in low};full={r['pair_id']:r for r in full};assert low.keys()==full.keys()
        mean,lo,hi=ci([float(full[k]['success'])-float(low[k]['success']) for k in full],[full[k]['source_group'] for k in full])
        coverage.append(dict(condition=condition,n=len(full),cov100_minus_cov30=mean,ci_low=lo,ci_high=hi,training_seed=0,
            interpretation='single initialization, equal10000 updates/effective32; source coverage changes, repetition frequency changes with fixed presentations'))
    csvsave(out/'ood_table.csv',tables);csvsave(out/'paired_effects.csv',effects);csvsave(out/'failure_types.csv',failures)
    csvsave(out/'coverage_effects.csv',coverage)
    training=[]
    for label in ['cov30','cov100']:
        path=ROOT/f'runs/week7/coverage_v1/{label}/training_protocol.json'
        if not path.exists():continue
        r=json.loads(path.read_text());done=(path.parent/'COMPLETE').exists()
        training.append(dict(model=label,status='complete' if done else 'running_or_pending',budget_updates=r['budget_updates'],micro_batch=r['micro_batch'],accumulation=r['accumulation'],effective_batch=r['effective_batch'],
            source_episodes=r['source_episodes'],train_windows=r['train_windows'],sample_presentations=r['total_sample_presentations'],equivalent_window_epochs=r['equivalent_window_epochs'],seed=r['seed'],
            elapsed_seconds=r.get('elapsed_seconds') if done else None,peak_allocated_GiB=r.get('peak_allocated_bytes',0)/1024**3 if done else None,
            protocol=str(path)))
    csvsave(out/'coverage_table.csv',training)
    csvsave(out/'episode_core.csv',[dict(backend=r['backend'],model=r['model'],condition=r['condition'],pair_id=r['pair_id'],source_group=r['source_group'],success=r['success'],steps=r['steps'],plan_time=r['plan_time'],position_error=r['position_error'],object_position_error=r['object_position_error'],angle_error_deg=r['angle_error_deg'],mpc_iterations=r['mpc_iterations'],failure_type=failure(r),failure_reason=r['failure_reason']) for r in allrows])
    roll=[];probe=[]
    for backend in ['dino','lewm']:
        for path in sorted((ROOT/f'runs/week7/rollout_v1/{backend}').glob('*/metrics.csv')):
            if not (path.parent/'COMPLETE').exists():continue
            detail=list(csv.DictReader(path.open()));buckets=defaultdict(list)
            for r in detail:buckets[(r['backend'],r['model'],r['condition'],r['horizon'],r['mode'],r['metric'])].append(r)
            for key,rs in buckets.items():
                mean,lo,hi=ci([float(r['value']) for r in rs],[r['source_group'] for r in rs]);roll.append(dict(zip(['backend','model','condition','horizon','mode','metric'],key),mean=mean,ci_low=lo,ci_high=hi,n=len(rs),source_groups=len(set(r['source_group'] for r in rs))))
            selection=json.loads((path.parent/'probe_selection.json').read_text())
            for metric,value in selection['real_dev_errors'].items():probe.append(dict(backend=backend,model=path.parent.name,metric=metric,dev_real_encoding_error=value,alpha=selection['alpha'],train_groups=64,dev_groups=20))
    csvsave(out/'reference_rollout.csv',roll);csvsave(out/'probe_metrics.csv',probe)
    text=['# W7：初始支持度偏移与数据覆盖','',
        '## 目的与实验边界','',
        '本实验检验：在同任务、匹配相对位姿与参考动作的条件下，把起点平移到训练初始位置分布的尾部，是否影响规划；另用两份从头训练权重检验较少来源组覆盖的影响。外观与执行噪声独立测试，不称作同一种 OOD。','',
        '这是初始坐标尾部支持度偏移。原离线完整轨迹曾访问这些坐标，不能称为严格未见状态区域。旧自训与官方权重的训练暴露不同，不能用四行权重成绩归因于数据量；覆盖因果对照只看本次 cov30/cov100。','',
        '## 冻结的协议与数据','',
        '按初始物体位姿（取整至0.001）分组：135组允许训练，20组开发，30组正式测试。每个正式来源组固定2对案例，共60对；ID/OOD 对整个推杆与物体共同做 x 平移，目标由同一25控制步参考动作产生，几何合法且重放只差平移。该分组是来源代理，无法证明原始示范之间独立。','',
        '30%版本为40/135组（29.63%），100%版本为留出开发/正式组后的135组；两份权重同一初始化、各10000次优化更新，microbatch8×累积4=effective32，每份呈现320000个训练窗口。冻结官方DINOv2，无decoder；保留原生输入、损失和优化器。固定更新预算意味着两者重复呈现频率不同。','',
        'CEM300候选、30精英、最多30轮；规划长度5模型步、动作组5控制步，每次执行25控制步，最多3轮MPC/75控制步。DINO保留模拟器辅助停止与原生内部评估；LeWM保留原生policy/solver和终止逻辑。控制10Hz、物理100Hz；源视频30fps编码不等于控制频率。DINO与LeWM计时范围不同，分开解释，不能直接排名速度。','',
        '扰动仅在开发集校准：当前/目标视觉输入统一红蓝通道×0.85；执行动作添加逐维有界均匀噪声±0.02，保留原生执行，不新增裁剪。校准依据可见性和参考动作可执行性，未用正式模型成功率选择强度。','',
        '## 当前执行状态','',f'- DINO 正式规划：{status["dino"]}',f'- LeWM 正式规划：{status["lewm"]}',
        f'- 已汇总正式 episode：{len(allrows)}；未完成时本文为进度报告，不是B验收报告。','',
        '## 规划结果：成功、偏差与成本','',
        '| 模型 | 条件 | 成功/案例 | 成功率95%组区间 | 平均规划秒 | 物体位置误差 | 朝向误差° |',
        '|---|---|---|---|---|---|---|']
    for r in tables:text.append(f'| {r["model"]} | {r["condition"]} | {r["successes"]}/{r["n"]} | {r["success_rate"]:.1%} [{r["ci_low"]:.1%}, {r["ci_high"]:.1%}] | {r["mean_plan_seconds"]:.2f} | {r["mean_object_position_error"]:.2f} | {r["mean_angle_error_deg"]:.2f} |')
    for backend in ['dino','lewm']:
        for model in sorted(set(r['model'] for r in tables if r['backend']==backend)):
            idrow=next((r for r in tables if r['model']==model and r['condition']=='id'),None)
            oodrow=next((r for r in tables if r['model']==model and r['condition']=='ood'),None)
            if not idrow or not oodrow:continue
            effect=next(r for r in effects if r['model']==model and r['condition']=='ood')
            text+=['',f'{model}：ID为{idrow["successes"]}/{idrow["n"]}，初始尾部偏移后为{oodrow["successes"]}/{oodrow["n"]}。配对下降区间为[{effect["ci_low"]:+.1%}, {effect["ci_high"]:+.1%}]，'+('支持本协议下成功率下降。' if effect['ci_low']>0 else '当前不能据此确认稳定下降，也不能当作两条件等效的证明。')]
            if idrow['success_rate']<.2:text+=['自训版本在ID中的基线已经较低，进一步下降的可观察空间有限；未见额外OOD下降不能证明其泛化稳健。']
    text+=['','区间按30个来源代理组重采样，同组两例一起处理。终端位置是512画布环境坐标单位，角度按周期计算；不是米。完整指标含95%尾部时延、执行步数和MPC轮数，见 ood_table.csv。模型调用明细保留在原始JSONL。','',
        '## 配对效应与可支持的结论','']
    for r in effects:text.append(f'- {r["model"]} / {r["condition"]}：ID减干预成功率 {r["id_minus_intervention"]:+.1%}，95%组区间 [{r["ci_low"]:+.1%}, {r["ci_high"]:+.1%}]；{r["interpretation"]}。')
    if not effects:text.append('正式评测尚未完整汇总，暂不判断是否存在稳健下降。')
    for r in coverage:text.append(f'- 覆盖对照 / {r["condition"]}：cov100减cov30成功率 {r["cov100_minus_cov30"]:+.1%}，95%组区间 [{r["ci_low"]:+.1%}, {r["ci_high"]:+.1%}]；只代表当前训练seed。')
    text+=['','覆盖对照须等cov30/cov100均完成后在相同案例配对分析；单训练seed只支持当前初始化下的观察，不足以声明跨seed稳健性。若没有稳健下降，保留未发现证据，不事后加大扰动或换正式难例。','',
        '## 预测质量与失败解释','',
        '参考动作自由预测采用规划原生单帧初始化，之后反馈自身预测；报告1/5模型步，即5/25控制步。它是W7短序列诊断，不替代W6历史3帧、20模型步实验。Probe仅在64个训练来源组拟合、20个开发来源组选ridge强度，正式组不参与；DINO仅在冻结编码器hash完全相同时共享视觉Probe，LeWM分表征拟合。真实编码Probe误差必须与预测编码误差同时解读，不能当作无误差物理解码器。','',
        '终端失败类型只描述位置/朝向残差，不能据此判定世界模型错误或CEM搜索不足。本轮保持同一规划器预算；若需要进一步归因，应结合W6固定动作证据或另设同模型单因素搜索对照。','',
        '## 产物与复现','',
        '- 配置：configs/ood/w7_protocol_v1.json；划分：splits/coverage_30_100_v1.json、w7_formal_tasks.json、w7_probe_v1.json。',
        '- 核心表：ood_table.csv、paired_effects.csv、failure_types.csv、episode_core.csv；预测补充：reference_rollout.csv、probe_metrics.csv。',
        '- 训练：runs/week7/coverage_v1/cov30 与 cov100，保留best/last、loss CSV、完整配置、seed与GPU记录。',
        '- 评测：runs/week7/{dino,lewm}/formal_v1；逐例JSON、计数、命令/实际动作与状态轨迹。预检和失败尝试独立保留。',
        '- B完成需正式矩阵及预测补充齐全并通过配对审计；不自动等于G7已找到可研究失效机制。','']
    (out/'README.md').write_text('\n'.join(text),encoding='utf-8')
    diagnostics=[]
    for backend in ['dino','lewm']:
        path=ROOT/f'runs/week7/diagnostics_v1/{backend}/results.json'
        if (path.parent/'COMPLETE').exists():diagnostics.extend(json.loads(path.read_text()))
    diagnosis_lines=['# W7：失败与机制诊断','','## 目的与取样规则','',
        '完整正式集的成功率与终态位置/朝向残差见主报告；这些残差只描述失败表现。本报告进一步检查固定实际动作的预测残差，以及同起点下已执行首个动作块与预先可达参考动作的原生目标代价。',
        '', '按预登记规则，在每个权重的ID/OOD成功组合、每个条件的官方/自训成功组合中取字典序首例，缺失组合不补造。该样本用于定位局部问题，不能作为全部失败的机制比例。',
        '', '## 可核查证据','',
        '| 模型 | 条件 | 案例 | 全episode成功 | 重放最大误差 | 实际动作预测长度 | 最小定位 |',
        '|---|---|---|---|---|---|---|']
    def diagnosis_cn(value):
        if value.startswith('selected_execution_shorter_than_one'):return '执行不足5控制步，不补造模型步/候选排序'
        if value.startswith('selected_execution_shorter'):return '执行不足25步，候选排序未评'
        if value.startswith('both_candidates'):return '两候选均达标，代价差不构成失败证据'
        if value.startswith('reference_not_feasible'):return '该条件参考动作未达标，不能归因搜索'
        if value.startswith('known_feasible'):return '局部已知候选搜索差距'
        if value.startswith('predicted_ranking'):return '局部模型代价排序错误'
        if value.startswith('execution_mismatch'):return '执行偏差或模型排序错误，待区分'
        return '目标代价与物理标准不一致/平局，未确定'
    for r in diagnostics:diagnosis_lines.append(f'| {r["model"]} | {r["condition"]} | {r["case_id"]} | {r["episode_success"]} | {r["replay_max_abs_error"]:.3g} | {r["actual_action_horizon"]} | {diagnosis_cn(r["diagnosis"])} |')
    if not diagnostics:diagnosis_lines+=['','诊断尚未完成，当前不作机制归因。']
    diagnosis_lines+=['','## 结论边界','',
        '- 已知可达参考动作的预测代价低于已选动作，支持该起点、该首个动作块存在已知候选搜索差距；不证明全局CEM不足，也不证明增加迭代必然改善。',
        '- 预测代价排序与实际端点编码的代价排序相反，支持局部模型代价排序错误；不等于它是完整episode失败的唯一原因。',
        '- 物理可达参考的真实编码代价并不更低时，只能说目标表征/物理标准不一致或存在近似平局，保留不确定；不能从单例把整种表征判为无效。',
        '- 执行噪声条件下，模型接收命令动作而环境执行加噪动作；其排序差异先标执行偏差或模型误差待区分，不直接归因于纯动力学错误。固定动作预测残差始终使用实际执行动作。',
        '- 已执行不足25个控制步的成功案例，不补造后续动作来完成候选比较，明确标ranking_not_assessed。Probe误差边界见probe_metrics.csv；精细接触/物理机制未由本诊断证明。','']
    diagnosis_lines+=['LeWM重放按正式HDF5的实际float32请求初始化。直接用打包前高精度请求曾在一条接触轨迹累积约0.01485偏差；改用实际请求后该例最大差约1.5e-5，通过原0.001容差。此修正只作用于诊断重放，未改正式案例、结果或阈值。','']
    (out/'w7_failure_analysis.md').write_text('\n'.join(diagnosis_lines),encoding='utf-8')
    (out/'status.json').write_text(json.dumps(dict(planning=status,formal_episodes=len(allrows),rollout_rows=len(roll),probe_rows=len(probe),selected_diagnostics=len(diagnostics)),indent=2)+'\n')
    print('W7_REPORT_UPDATED',status,len(allrows),flush=True)
if __name__=='__main__':main()
