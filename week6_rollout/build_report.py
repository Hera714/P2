"""Build W6 core evidence and conservative conclusions from measured artifacts."""
import csv,json,shutil
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/week6'

def savecsv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    rows=list(csv.DictReader((OUT/'rollout_horizon.csv').open()))
    audit=json.loads((OUT/'preparation/data_audit.json').read_text())
    metadata=json.loads((OUT/'measurement_metadata.json').read_text())
    checks=json.loads((OUT/'contract_checks.json').read_text())
    association=[];case_lines=[];statuses=[];failure_rows=[];ranking_rows=[]
    for backend in ['dino','lewm']:
        folder=OUT/'failure'/backend;rs=json.loads((folder/'results.json').read_text())
        assert len(rs)==40 and all(r['replay_match'] for r in rs)
        key='visual' if backend=='dino' else 'embedding'
        for model in ['official','trained']:
            selected=[r for r in rs if r['model']==model];grouped={}
            for r in selected:
                with np.load(folder/f'{model}_{r["case_id"]}.npz') as z:
                    # First step fixes exposure length; mean/final errors are duration-confounded.
                    error=float(z['mse_'+key][0])
                    first=float(z['mse_'+key][0]);last=float(z['mse_'+key][-1])
                grouped.setdefault(r['source_episode'],[]).append((error,float(r['success'])))
                failure_rows.append(dict(backend=backend,model=model,case_id=r['case_id'],success=r['success'],
                    source_episode=r['source_episode'],history=1,effective_horizon=r['effective_horizon'],
                    first_step_mse=first,final_mse=last,mean_mse=r[key+'_mse_mean'],
                    persistence_mean_mse=r[key+'_persistence_mse_mean'],action_mean_control_response=r[key+'_action_response_mse_final'],
                    contact_steps=r['contact_steps'],first_contact_step=r['first_contact_step'],
                    final_position_error=r['final_position_error'],replay_max_abs_error=r['replay_max_abs_error']))
            xy=np.array([np.mean(v,axis=0) for v in grouped.values()]);valid=np.ptp(xy[:,1])>0
            rho=float(spearmanr(xy[:,0],xy[:,1]).statistic) if valid else None
            association.append(dict(backend=backend,model=model,predictor='first_step_latent_mse',
                outcome='source_episode_mean_success',rho=rho,source_episodes=len(xy),windows=len(selected),
                limitation='Exploratory grouped association; different native protocols and few sources; no causal interpretation.'))
        pairs=json.loads((OUT/f'{backend}_paired_fixed_actions.json').read_text())
        grouped={}
        for r in pairs:grouped.setdefault((r['case_id'],r['source_model']),{})[r['predicting_model']]=r
        for (cid,source),g in grouped.items():
            assert set(g)=={'official','trained'}
            assert g['official']['horizon']==g['trained']['horizon']
            status='成功' if g['official']['source_success'] else '失败'
            case_lines.append(f'| {backend} | {cid} | {source}（{status}） | {g["official"]["horizon"]} | {g["official"]["mean_mse"]:.4f} | {g["trained"]["mean_mse"]:.4f} |')
        failed=[r for r in pairs if not r['source_success']]
        assert failed and all(r['mean_mse']>0 for r in failed)
        statuses.append(dict(backend=backend,gate='measurement_and_prediction_residual_localization_passed',
            evidence='Both weights predict identical real executed actions on outcome-stratified cases; full simulator replay matches; nonzero forecast residual observed.',
            unresolved='Prediction residual does not establish it is the sole cause of planning failure. Goal representation and CEM contribution remain uncertain; physical probes have material error.'))
        ranking=json.loads((OUT/f'{backend}_ranking_diagnostic.json').read_text())
        for r in ranking:
            r['search_attribution_valid']=r['predicting_model']==r['source_model']
            if not r['search_attribution_valid'] and 'search_gap' in r['diagnosis']:
                r['diagnosis']='other_weight_counterfactual_lower_reference_cost; not_attributable_to_original_search'
            for candidate,v in r['candidates'].items():
                ranking_rows.append(dict(backend=backend,model=r['predicting_model'],case_id=r['case_id'],source_model=r['source_model'],
                    candidate=candidate,predicted_cost=v['predicted_native_cost'],realized_cost=v['realized_native_cost'],
                    physical_success=v['physical']['success'],position_error=v['physical']['position'],angle_error_deg=v['physical']['angle_deg'],
                    search_attribution_valid=r['search_attribution_valid'],diagnosis=r['diagnosis']))
        (OUT/f'{backend}_ranking_diagnostic.json').write_text(json.dumps(ranking,indent=2),encoding='utf-8')
        assert any(r['predicting_model']==r['source_model'] and 'forward_model_ranking_error' in r['diagnosis'] for r in ranking)
        statuses[-1]['gate']='local_prediction_vs_search_diagnostic_passed'
        statuses[-1]['evidence']='Known reachable reference vs executed first-MPC-block actions; native predicted and realized costs compared; ranking inversion under the actual source model proves local forward-cost ranking error. DINO additionally has a known lower-predicted-cost feasible candidate missed by bounded CEM.'
    savecsv(OUT/'failure_episode_metrics.csv',failure_rows)
    savecsv(OUT/'candidate_ranking.csv',ranking_rows)
    (OUT/'error_success_association.json').write_text(json.dumps(association,indent=2),encoding='utf-8')
    (OUT/'gate_g6.json').write_text(json.dumps(statuses,indent=2),encoding='utf-8')
    table=[]
    for backend,component in [('dino','visual'),('dino','proprio'),('lewm','embedding')]:
        for model in ['official','trained']:
            found=[next(float(r['mean']) for r in rows if r['backend']==backend and r['model']==model and r['mode']=='free' and r['metric']=='latent_standardized_mse_'+component and int(r['horizon'])==h) for h in [1,5,10,20]]
            table.append('| '+backend+' / '+model+' / '+component+' | '+' | '.join(f'{v:.4f}' for v in found)+' |')
    probe=list(csv.DictReader((OUT/'probe_metrics.csv').open()))
    probetable=[]
    for backend in ['dino','lewm']:
        for model in ['official','trained']:
            vals=[next(float(r['mean']) for r in probe if r['backend']==backend and r['model']==model and r['metric']==k) for k in ['agent_position','object_position','object_angle_deg','agent_velocity']]
            probetable.append('| '+backend+' / '+model+' | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
    (OUT/'README.md').write_text('''# W6：动力学预测与规划结果诊断

2026-12-03。DINO-WM、LeWM 均已完成本轮固定动作预测、Probe 和 W5 闭环重放诊断，全部在51337现有环境串行计算。未训练新的世界模型，也未重跑整套规划评测。

## 数据、版本与边界

- 两后端主评测均使用同一批DINO原始validation观测、状态和实际离线动作：30窗口/10来源序列，每条3个预先确定的位置。21条validation序列中11条不满足保守115帧要求，逐horizon数量见preparation/data_audit.json。不是30个独立episode，也不是三模型正式泛化排名。
- 原生切片保守要求115帧；本次最远观测索引为110，实际输入动作到109。该规则比最小111帧要求更保守，排除数量按115记录，不把被排除序列算模型失败。
- Probe训练64个初始物体配置组×8帧=512帧；开发16组×8帧=128帧。两分区及评测起始物体配置组不重叠。train共18685条序列，但只有185组相同初始物体配置；此分组是来源代理，不证明完整示范谱系独立。与val的21组初始物体配置无重叠。
- DINO自训为总预算10000更新中的best **9000步**，官方latest；LeWM自训best **9500步**，last为10000步。路径、配置与SHA256见各extraction_v1/*/*/provenance.json和preparation/inventory.json。
- LeWM的HDF5与DINO训练数据episode长度全部一致，32条抽样物理状态最大差约1.82e-5。不能把LeWM既有clip-level划分称为episode隔离泛化；官方权重训练曝光仍未知。
- 主评测是任务/数据对齐的诊断协议：各自保留原生图像和动作归一化，LeWM只输入图像/动作，不添加proprio或物体真值输入。DINO保持视觉+proprio及自身预测反馈。
- 源视频实际编码30fps；模拟器控制10Hz、物理100Hz，每控制步10个子步。模型步5控制步=0.5秒；1/5/10/20模型步对应5/25/50/100控制步。播放fps单列，不能把它当控制频率。离线状态标签来自原数据，W5重放核验不能替代原数据所有隐藏物理状态的可恢复性证明。

## Free rollout 与 teacher-forced

真实历史为控制索引0、5、10；首个预测对应15。free rollout之后只反馈自身预测，输入固定真实动作；DINO预测proprio latent一起反馈。teacher-forced在每个目标位置重新使用前三个真实观测，仅是对应位置的一步误差，不是多步free预测。

首步free/teacher最大差：DINO为0，LeWM约3.61e-6以内。DINO两个权重的真实视觉编码完全一致。所有120个模型/窗口组合均产生20步有限预测。

## 多步误差

下表是train通道标准差归一化后的MSE，统计先在来源episode内平均、再对10个来源平均；图的95%区间为来源episode分组bootstrap，2000次、seed20261203。std下限固定1e-3，仅train拟合。LeWM的两个encoder不同，数值仅用于各自horizon趋势，不跨表示排名。

| 模型 / 权重 / 分量 | 1步 | 5步 | 10步 | 20步 |
|---|---:|---:|---:|---:|
'''+ '\n'.join(table)+'''

自由滚动误差随horizon增长，一步teacher-forced明显低估长期自反馈误差。该现象说明存在误差累积，不足以单独解释规划失败或跨模型机制优劣。

![Rollout](../../figures/rollout_error_vs_horizon.png)

## Probe 自身误差

轻量ridge：DINO为4×4空间池化patch特征+proprio embedding；LeWM为原生CLS embedding。train拟合标准化及回归，dev在alpha={0.01,1,100}中选参，eval不参与选择。DINO另训练一个共享视觉-only Probe，复用于两权重，见dino_shared_visual_probe_metrics.csv；融合Probe因proprio encoder不同单列。

| 模型 / 权重 | 推杆位置 | 物体位置 | 物体角度° | 推杆速度 |
|---|---:|---:|---:|---:|
'''+ '\n'.join(probetable)+'''

位置是512画布环境坐标单位，速度是同坐标单位/秒，不是米；角度按sin/cos预测并用周期误差评价。表中是开发集真实编码误差，不是动力学预测误差。物体速度不在7维state标签中，未冒充已测得。

这些误差不可忽略，尤其LeWM自训位置/朝向Probe。物理预测图同时展示真实编码与预测编码经过Probe后的误差；曲线包含测量偏差和预测latent分布外误差，不允许把两者简单相减得到“纯动力学误差”。部分角度误差随horizon下降也不能据此声称长期预测更准。

## 闭环配对诊断与 G6

W5 DINO预算对照30轮/seedoffset0的20案例×2权重，以及LeWM共同任务smoke20×2权重，全部保留，不按成功率筛选。共80条轨迹逐控制步重放均匹配：DINO最大差0；LeWM约3.05e-5，阈值1e-3。接触来自实际Pymunk agent/object碰撞回调累计点数，非距离代理。

闭环重新编码预测保持W5实际单帧初始化，最长15模型步，不能混入主实验的3帧/20步曲线。原W5两权重执行动作可能不同；为避免混淆，另按每种成败组合选择字典序首例，两权重预测同一条已执行真实动作，见paired_fixed_actions.json。

| 后端 | 案例 | 固定动作来自 | 有效horizon | 官方raw latent MSE | 自训raw latent MSE |
|---|---|---|---:|---:|---:|
'''+ '\n'.join(case_lines)+'''

DINO两权重共享真实视觉表示，可以在这一视觉分量内解释配对残差差异；LeWM两列属于不同表示，不能据raw MSE横向排名。案例图按成败组合选首例，共14张，含成功对照，选择规则与数值均保存。

**G6测量与局部定位通过，两后端均有证据**：下面的最小候选替代实验验证了可达参考动作，并在产生原动作的同一模型内发现预测/真实代价排序反转或已知可行候选搜索差距。它不依赖Probe，不重新搜索CEM，也不能解释成重放失败。**排他性根因仍不确定**：没有据此证明该局部错误是整条episode失败的唯一或主因；物理轨迹的精细解读仍受Probe限制。

W5同模型10/30/60轮CEM已有对照：更大预算没有一致收益。该证据可排除“单纯多迭代一定解决”的推断，不能证明CEM全局最优。后续只有开发集证据支持时再做单因素目标代价/接触分析，不因本轮结果修改正式难例或成功标准。

误差–成功关联使用共同的第一预测步以避免失败运行更长造成暴露时长混淆；按来源episode聚合，结果见error_success_association.json。来源少且协议不同，仅探索性相关，不作因果解释，不使用eval挑阈值。

## 产物与复现

- rollout_horizon.csv / rollout_per_window.csv：全部汇总及逐窗口数值；probe_metrics.csv：Probe自身误差；dino_shared_visual_probe_metrics.csv：共享视觉Probe。
- failure_episode_metrics.csv / failure/*/results.json：80条诊断、接触、最终偏差与预测残差；paired_fixed_actions.json：同动作两权重对照。
- measurement_metadata.json / contract_checks.json / gate_g6.json：时间、数据、版本与Gate边界。
- figures提供PNG/PDF/SVG；18张图均通过渲染版式、字体及碰撞检查并人工检查，QA单列。图带来源分组区间；案例图和候选诊断为确定性案例，不画虚构重复误差棒。候选代价只在各自面板内解释。
- 数据、权重、逐步图像/latent缓存保留服务器runs/week6_rollout；本地只同步核心统计、Probe、小数值案例与图。无需新LeWM服务器。
''',encoding='utf-8')
    shutil.copy2(OUT/'rollout_horizon.csv',ROOT/'reports/rollout_horizon.csv')
    shutil.copy2(OUT/'probe_metrics.csv',ROOT/'reports/probe_metrics.csv')
    (ROOT/'reports/w6_data_audit.md').write_text('# W6数据契约与隔离审计\n\n见[完整报告](week6/README.md)的“数据、版本与边界”；机器可读证据为[数据审计](week6/preparation/data_audit.json)、[时间与代码元数据](week6/measurement_metadata.json)和[运行核验](week6/contract_checks.json)。所有排除基于长度/数据契约，未按模型成败筛选。\n',encoding='utf-8')
    diagnostic='''
### 最小候选替代实验：具体定位证据

不重新运行CEM。在同一真实起点、目标、25控制步预算下，比较W5第一轮实际动作与原始参考动作。参考动作经模拟器验证均可达目标；从未作为特权输入提供给原规划器。按原生末帧代价计算预测值和实际执行后真实编码值，DINO使用visual MSE + proprio MSE（alpha=1），LeWM使用192维embedding平方误差之和。模拟器物理状态只用于核验可达性。

| 同一模型 / 案例 | 选中动作预测代价 | 参考动作预测代价 | 选中动作真实编码代价 | 参考动作真实编码代价 | 局部证据 |
|---|---:|---:|---:|---:|---|
| DINO自训 / validation_000 | 0.2487 | 0.4972 | 0.9574 | 0.0000 | 预测排序与真实排序反转，前向预测代价排序错误 |
| DINO官方 / validation_006 | 0.8422 | 0.4824 | 0.9706 | 0.0000 | 已知可达动作在模型内也更优，有限预算搜索存在已知候选差距 |
| LeWM官方 / smoke_010 | 5.1069 | 53.7049 | 317.8199 | 0.2693 | 预测把未达目标动作排在可达动作之前，前向预测代价排序错误 |

这些对照使用产生原动作的同一模型，能定位该次决策中的预测排序错误或搜索差距，满足两后端的局部G6证据。跨权重重评分另列，不能用另一个权重的较低代价推断原规划器搜索不足。完整精度、物理误差和全部预选案例见candidate_ranking.csv。

它们只定位第一轮MPC决策，不证明整条episode的唯一根因；目标表示和搜索在其他案例的贡献仍不确定。参考动作不是全局最优性证明，也不改变原评测成功率。诊断仅CPU执行，未占用后续GPU。
'''
    with (OUT/'README.md').open('a',encoding='utf-8') as f:f.write(diagnostic)
    (ROOT/'reports/w6_failure_analysis.md').write_text('# W6失败定位与结论边界\n\n见[完整报告](week6/README.md)及[完整候选代价](week6/candidate_ranking.csv)。\n\n'+diagnostic+'\n\n'+ '\n'.join(f'- {r["backend"]}/{r["model"]}：第一步误差与来源级成功率Spearman rho={r["rho"]}，n={r["source_episodes"]}个来源（{r["windows"]}窗口）。' for r in association)+'\n\n不同原生协议分别统计。样本少，第一步误差不概括长期误差，也不作因果推断。完整接触、最终偏差见[逐episode指标](week6/failure_episode_metrics.csv)。\n',encoding='utf-8')
    from report_narrative import readable
    from research_analysis import analyze
    from research_report import build
    analyze(ROOT)
    build(ROOT)
    readme=OUT/'README.md'
    readme.write_text(readable(readme.read_text(encoding='utf-8')),encoding='utf-8')
    from build_gate import build as build_gate
    build_gate(ROOT)
    print('W6 report, association and Gate evidence built')

if __name__=='__main__':main()
