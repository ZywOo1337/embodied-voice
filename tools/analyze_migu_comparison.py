"""Cluster-paired descriptive uncertainty for frozen synthetic experiments."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import random

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'outputs'/'paper_comparison_20261027'
regimes=['clean','moderate','severe','mismatch']
comparisons=[('noisy_identity','ideal_identity'),('noisy_task','ideal_task'),('noisy_task','noisy_identity')]
rng=random.Random(20261027)


def interval(xs,draws=5000):
    # Equal resampling of scene families, each family's precomputed mean.
    sims=sorted(sum(rng.choice(xs) for _ in xs)/len(xs) for _ in range(draws))
    return [sims[int(.025*(draws-1))],sims[int(.975*(draws-1))]]


result={'scope':'conditional_on_12_synthetic_scene_families_not_real_population_or_paper_superiority',
        'cluster':'scene_family_id', 'bootstrap':{'draws':5000,'seed':20261027,'sampling':'12 family means with replacement'},
        'comparisons':[],'regimes':{}}
lines=['# 同约束论文启发基线对照：合成场景','',
       'MIGU 论文 §IV-D 启发的单轮属性二分、候选质量90%截断与回答后 MAP；本实验不是作者代码复现。',
       '每档 12 个人工构造场景族、264 个候选真值场景×10 次合成采样；场景族遵循已使用的模板，不能当作独立真人或新任务类型。',
       '同条件四个策略共享输入、约束和环境通道；匹配噪声时带噪策略读取的规划通道等于真实采样通道（oracle 已知），mismatch 档以 moderate 估计 severe 环境。',
       '模拟时长不是实测对话延迟。计算耗时为并发运行中单次记录，不用于性能优劣结论。','']
for regime in regimes:
    path=folder/f'migu_matched.{regime}.json';raw=path.read_bytes();data=json.loads(raw)
    episodes=data['episodes']; summaries=data['summary'];result['regimes'][regime]={'sha256':hashlib.sha256(raw).hexdigest(),'summary':summaries}
    lines.extend([f'## {regime}','', '| 策略 | 成功 | 误执行 | 未执行 | 提问次数 |','|---|---:|---:|---:|---:|'])
    for s in summaries:
        n=s['n'];lines.append(f"| {s['policy']} | {s['success']}/{n} ({s['success']/n:.2%}) | {s['wrong']}/{n} ({s['wrong']/n:.2%}) | {s['not_executed']}/{n} | {s['questions']}/{n} ({s['questions']/n:.2%}) |")
    lines.append('')
    grouped=defaultdict(dict)
    for e in episodes:
        if e['task_class']=='actionable':grouped[(e['case_id'],e['trial'])][e['policy']]=e
    for a,b in comparisons:
        byfamily=defaultdict(list);counts=defaultdict(int)
        for key,values in grouped.items():
            x=values[a];y=values[b]
            delta=int(x['success'])-int(y['success']); byfamily[x['case_group']].append(delta)
            counts['a_success_b_not']+=int(delta==1);counts['b_success_a_not']+=int(delta==-1)
            counts['same_success_status']+=int(delta==0)
        means=[sum(v)/len(v) for _,v in sorted(byfamily.items())]
        if len(means)!=12 or len({len(v) for v in byfamily.values()})!=1:raise ValueError('Unexpected family structure')
        diff=sum(means)/len(means);lo,hi=interval(means)
        row={'regime':regime,'a':a,'b':b,'success_difference':diff,'family_bootstrap_95':[lo,hi],
             'family_wins':sum(v>0 for v in means),'family_losses':sum(v<0 for v in means),'family_ties':sum(v==0 for v in means),
             'paired_episode_counts':dict(counts)}
        result['comparisons'].append(row)
        lines.append(f"- {a} − {b} 成功率差 {diff*100:+.2f} 个百分点；按 12 族重采样的条件95%区间 [{lo*100:+.2f}, {hi*100:+.2f}]；按族 {row['family_wins']} 胜、{row['family_losses']} 负、{row['family_ties']} 平；逐回放成功交换 {counts['a_success_b_not']} 对 {counts['b_success_a_not']}。")
    lines.append('')
lines.extend(['## 解释边界','',
 '重复次数不是 2640 个独立受试者。bootstrap 只表达这12个生成场景族内部的条件变异；这些族共享设计模板，不能据此推广真实世界或声明统计显著优于论文。',
 '相同 case 和 trial 且选择相同问题时共享随机数；如果两个策略选择不同问题，其采样独立使用各问题键，不能声称逐回放两者得到同一回答。',
 'MIGU 原文模型包含 RGB-D、手势几何、VLM 属性和后续操作规划；本符号适配不实现这些环节。每种策略遇到不可靠场景统一暂停，遇到无法归一的回答统一暂缓。',
 '切换成本、奖励标度、损失函数、候选先验、通道精度以及场景生成机制均会影响结果；模型时长并不是真实采集。'])
out=folder/'migu_matched.analysis.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(folder/'migu_matched.analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines))
