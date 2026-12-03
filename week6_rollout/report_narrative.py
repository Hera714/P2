"""Keep the generated README question-led rather than a variable inventory."""
def readable(text):
    sections=[
        ('数据、版本与边界','确认比较对象、样本来源和时间尺度，防止训练曝光或长度差异冒充模型差异。',
         '本轮是固定版本、同动作的动力学诊断；30窗口仅来自10条序列，不是30个独立来源，也不是重新封存的泛化测试。'),
        ('Free rollout 与 teacher-forced','区分真实历史辅助的一步预测，与持续反馈自身预测的长期预测。',
         '首步对齐核验通过；后续差异来自两种不同反馈协议，不能把teacher-forced的一步结果当长期规划可靠性。'),
        ('多步误差','观察预测越远时误差是否累积，并检查训练loss或一步误差是否掩盖长期问题。',
         '本轮发现自由滚动误差累积；它支持继续做局部决策诊断，但不能单独判定失败由模型、目标表示还是搜索造成。'),
        ('Probe 自身误差','先测量状态读出器本身有多准，再决定物理预测误差可以解释到什么程度。',
         'Probe已经能读出部分状态，但误差不可忽略；尤其不能把速度读出误差都归给视觉encoder。表中是参与选参的开发集结果，不是独立测试成绩，也不是不可降低的硬误差下限。'),
        ('闭环配对诊断与 G6','沿W5真正执行过的动作重建未来，先排除重放问题，再检查预测与规划决策。',
         '固定动作残差证明预测不完美，但仅此还不能定位失败原因；下方可达候选的预测/真实代价排序对照提供了更具体的局部证据。')]
    for title,purpose,conclusion in sections:
        marker='## '+title+'\n'
        start=text.index(marker)
        end=text.find('\n## ',start+len(marker))
        if end<0:end=len(text)
        body=text[start+len(marker):end].strip()
        replacement=marker+'\n**目的**：'+purpose+'\n\n**验证方法与结果**\n\n'+body+'\n\n**结论与限制**：'+conclusion+'\n'
        text=text[:start]+replacement+text[end:]
    text=text.replace('轻量ridge：',
        'Probe是额外的状态读出器：把真实观测的编码映射为物理状态，此处尚未经过未来预测。ridge是带正则化的线性回归。位置与速度报告二维误差向量长度的平均值，角度报告最短周期角度差的平均值。\n\n轻量ridge：',1)
    text=text.replace('DINO两权重共享真实视觉表示，可以在这一视觉分量内解释配对残差差异；',
        '表中误差是有效未来各步的平均latent MSE，不是最终位置误差或目标代价。“固定动作来自trained（失败）”表示动作由自训模型在原W5失败执行中产生；官方列只是对同一动作的反事实预测，不意味着官方执行该动作会成功。例如validation_000上官方0.2190、自训0.8589，说明前者更准确地预测了这条失败动作的视觉后果。\n\nDINO两权重共享真实视觉表示，可以在这一视觉分量内解释配对残差差异；',1)
    guide='''
## 阅读导览：本轮想回答什么？

本轮旨在解释“模型对未来的预测，在哪里与真实执行不一致”。先核实比较协议，再看多步误差；通过Probe检查物理解释是否可靠；最后用真实闭环案例和可达参考动作区分预测排序问题与搜索差距。

**本轮得到的三个结论**：自由滚动会累积误差，一步预测不足以描述长期可靠性；Probe本身有明显误差，精细物理轨迹结论需要谨慎；具体决策中既能发现前向预测排序错误，也能发现有限预算搜索差距，不能把所有失败归给同一模块。整条episode的唯一根因仍不确定。

研究问题、后续优先级和历史长度讨论见[W6研究判断](../../docs/w6_research_questions.md)。读图时先看各节目的和结论，完整参数及变量保留在配置、CSV/JSON和运行手册中。

'''
    marker='## 数据、版本与边界'
    text=text.replace(marker,guide+marker,1)
    # Keep the evidence and research discussion before the file inventory.
    start=text.index('## 产物与复现')
    end=text.index('### 最小候选替代实验：具体定位证据',start)
    inventory=text[start:end].strip()
    text=text[:start]+text[end:]
    text=text.replace('### 最小候选替代实验：具体定位证据','## 最小候选替代实验：具体定位证据',1)
    text=text.replace('不重新运行CEM。在同一真实起点、目标、25控制步预算下，',
        '**目的**：区分模型把动作后果预测错，与搜索没有找到模型内已更优的候选。\n\n**验证方法与结果**：不重新运行CEM。在同一真实起点、目标、25控制步预算下，',1)
    text += '\n\n![候选代价诊断](../../figures/candidate_cost_diagnostic.png)\n\n图中每个面板使用各自模型的原生代价，只比较同一面板内的预测与真实编码排序，不跨面板比较数值。\n'
    from pathlib import Path
    research=(Path(__file__).resolve().parents[1]/'docs/w6_research_questions.md').read_text(encoding='utf-8')
    # The standalone chapter lives in docs; the integrated copy lives in reports/week6.
    research=research.split('\n',1)[1].replace('\n## ','\n### ').replace('(../reports/week6/','(')
    text+='\n\n## C. 拓展研究问题：目的、结果与研究取舍\n'+research
    inventory=inventory.replace('- rollout_horizon.csv / rollout_per_window.csv：全部汇总及逐窗口数值；probe_metrics.csv：Probe自身误差；dino_shared_visual_probe_metrics.csv：共享视觉Probe。',
        '- [多步误差汇总](rollout_horizon.csv)与[逐窗口数值](rollout_per_window.csv)；[Probe自身误差](probe_metrics.csv)与[共享视觉Probe](dino_shared_visual_probe_metrics.csv)。')
    inventory=inventory.replace('- measurement_metadata.json / contract_checks.json / gate_g6.json：时间、数据、版本与Gate边界。',
        '- [时间与代码元数据](measurement_metadata.json)、[运行契约核验](contract_checks.json)、[权重与归一化](model_provenance.json)、[Gate边界](gate_g6.json)。')
    inventory+='\n- [W6任务验收清单](../../docs/w6_status.md)、[数据审计](../w6_data_audit.md)、[失败分析](../w6_failure_analysis.md)、[运行手册](../../week6_rollout/RUNBOOK.md)。\n'
    inventory+='- [Gate G6逐项核对单](gate_g6_checklist.json)；[完整Probe真实/预测误差表](../probe_metrics.csv)含208行，开发集读出与主评测各horizon、free/teacher-forced分别标识；[短序列补充状态](supplementary_rollout_status.json)不把未运行项当成20步结果。\n'
    receipt_path=Path(__file__).resolve().parents[1]/'reports/week6/cleanup_result.json'
    if receipt_path.exists():
        import json
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        if 'post_cleanup_metric_reproduction' in receipt:
            inventory+=f'\n**推送后清理记录**：核心归档提交`{receipt["archive_commit"][:7]}`确认推送后，精简60份完整视觉token缓存并删除4份冗余smoke NPZ，释放{receipt["bytes_freed"]/1024**3:.3f} GiB。保留池化特征及逐模型步误差，CPU重建的horizon汇总、逐窗口数值和Probe开发集baseline与归档数值差异均为0。完整记录见[cleanup_result.json](cleanup_result.json)。\n'
    return text+'\n\n'+inventory+'\n'
