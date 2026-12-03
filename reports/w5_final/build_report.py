import csv,json
from pathlib import Path
root=Path(__file__).parent;data=json.loads((root/'metrics.json').read_text())
lines=['# W5 完整指标与图像汇总','', '日期：2026-12-03。来自现有原始评测记录，仅CPU聚合，不新增GPU评测。主实验共1460条运行记录（包括重复预算/seed，不是1460个独立环境样本；工程preflight不计入）。','',
'DINO-WM v1阶段时间含规划、环境评估、绘图及最终评估；v2预算时间含planner内部评估/绘图，排除最终评估。LeWM时间仅同步CEM.solve。JEPA时间含native CEM每轮图像decoder。不得把这些时间直接当作同范围模型速度。','',
'LeWM原20/50/100来自训练源，clip级训练划分不保证这些完整episode未见；共同20例另用DINO验证源。DINO原三组分别来自7条不重叠来源轨迹；共同20例及DINO预算20窗口也来自7条轨迹。LeWM预算为20来源episode×3planner seeds。95%区间按来源episode分组bootstrap，重复seed/相邻窗口不是独立轨迹。','']
flat=[]
for key,rows in data.items():
    if key.endswith('_changes'):continue
    lines+=['## '+key,'','|模型|n|来源轨迹|成功|成功率|95%分组区间|平均秒|P50秒|P95秒|平均MPC|平均控制步|',
            '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        def fmt(v):return '—' if v is None else f'{v:.3f}'
        lo,hi=r['cluster_ci'];lines.append(f"|{r['model']}|{r['n']}|{r['source_episodes']}|{r['successes']}/{r['n']}|{r['success_rate']:.1%}|{lo:.1%}–{hi:.1%}|{fmt(r['mean_time'])}|{fmt(r['p50_time'])}|{fmt(r['p95_time'])}|{fmt(r['mean_mpc'])}|{fmt(r['mean_steps'])}|")
        flat.append(dict(experiment=key,**{k:v for k,v in r.items() if not isinstance(v,(list,dict))},ci_low=lo,ci_high=hi))
    lines+=['','|模型|平均候选rollout批调用|平均predictor批调用|平均候选序列|平均原生score|平均位置联合误差|平均角度误差(度)|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('|'+r['model']+'|'+'|'.join(fmt(r[k]) for k in ['mean_rollout_calls','mean_predict_calls','mean_candidates','mean_score','mean_position_error','mean_angle_error_deg'])+'|')
    lines+=['','时间定义：`'+rows[0]['time_scope']+'`。','']
    for r in rows:lines.append('- '+r['model']+' 失败原因：`'+json.dumps(r['failure_reasons'],ensure_ascii=False)+'`。')
    lines+=['']
for family in ['dino','lewm']:
    lines+=['## '+family+' 预算配对变化（相对30次迭代）','','|模型|对照预算|n|救回|丢失|成功率净差|95%分组区间|','|---|---:|---:|---:|---:|---:|---|']
    for r in data[family+'_budget_changes']:
        lines.append(f"|{r['model']}|{r['compared_iterations']}|{r['n']}|{r['rescued']}|{r['lost']}|{r['delta']*100:+.2f}百分点|{r['cluster_ci'][0]*100:+.2f}至{r['cluster_ci'][1]*100:+.2f}百分点|")
    lines+=['']
lines+=['## 结论边界','',
'- DINO自训10000更新预算、冻结DINOv2、无decoder；LeWM best9500更新，训练总10000更新；JEPA为official-pretrained / different-training-data参考。均不代表已完成完整官方训练预算。',
'- 30→60迭代：DINO官方无变化，自训净增1/60；LeWM官方净增0/60，自训净减2/60。未观察到足以解释模型差距的稳健大幅收益，不据此证明模型必错或搜索已最优。',
'- 不同预算的60次运行是同20案例×3seed，不能按60独立来源计算泛化区间。DINO只7来源，统计与推广尤其有限。',
'- 共同20参考行沿用DINO smoke而非新增DINO结果：DINO官方15/20、自训14/20；LeWM官方17/20、自训1/20；JEPA15/20。跨模拟器状态、decoder、replan和早停不同，不作严格模型排名。',
'- DINO记录initial_state含请求重置语义，LeWM是实际环境状态；另以CPU回放实际DINO初始核验时12/20在1e-5内一致，余下仍有差异。goal重建与DINO旧记录核验容差1e-3。',
'- DINO/JEPA连续coverage未导出则为null；LeWM score为累计负state_dist，JEPA score为另一原生累计奖励，两者不可直接比。全state_dist含速度，不是位置误差或coverage。',
'- 图中实测点未拟合/插值；误差棒为95%来源episode分组bootstrap，不说明普遍最优预算。','',
'## 图像','']
for name in ['dino_stages','lewm_stages','dino_budget_seconds','dino_budget_calls','lewm_budget_seconds','lewm_budget_calls','common20_reference']:
    lines+=['### '+name,'','!['+name+']('+name+'.png)', '','[PDF]('+name+'.pdf) / [SVG]('+name+'.svg)','']
(root/'W5_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with (root/'all_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
print('Wrote complete report and',len(flat),'aggregate metric rows')
