"""Paired scenario-family summaries of original system and paper-inspired control."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,random

ROOT=Path(__file__).resolve().parents[1]; folder=ROOT/'outputs'/'paper_comparison_20261027';rng=random.Random(20261027)
comparisons=[('consequence_one_round','ideal_identity'),('consequence_three_rounds','ideal_identity'),
             ('consequence_one_round','noisy_identity'),('consequence_three_rounds','consequence_one_round')]

def interval(values):
    xs=sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(5000))
    return [xs[int(.025*(len(xs)-1))],xs[int(.975*(len(xs)-1))]]

result={'scope':'synthetic_same_generator_heldout_family_ids; no raw speech or robot',
        'bootstrap':'5000 resamples of 12 generated family means; conditional descriptive interval only',
        'cases':{},'comparisons':[],'summary':{}}
lines=['# 原系统与近期论文启发对照：同一合成场景','',
 '原系统调用项目现有 choose/posterior，保留全部候选，允许全部声明问题类型、执行或暂缓；1轮和3轮分别评价。',
 '对照按 MIGU §IV-D 公式适配：保留累计90%候选，选二元问题、最多一轮，规划和更新均按理想回答，随后 MAP 执行；二元问题是合成题库映射，并无 VLM 属性检测和已指定属性排除；未实现手势、原论文动作规划，也非作者代码。',
 '两者对同场景、目标、问题回答通道和随机种子评测，但可用问题、是否截断、行动/暂缓和轮次不同，因此属于组合策略比较。\n']
for regime in ['clean','moderate','severe','mismatch']:
    data=json.loads((folder/f'migu_matched.{regime}.json').read_text(encoding='utf8'))
    system=json.loads((folder/f'consequence.{regime}.json').read_text(encoding='utf8'))
    casepath=ROOT/'data'/'paper_comparison_20261027'/f'cases.{regime}.jsonl'
    cases={x['id']:x for x in map(json.loads,casepath.read_text(encoding='utf8').splitlines())}
    grouped=defaultdict(dict)
    for ep in data['episodes']+system['episodes']:
        if ep['task_class']=='actionable':grouped[(ep['case_id'],ep['trial'])][ep['policy']]=ep
    dropped=Counter()
    for case_id,c in cases.items():
        ep=grouped[(case_id,0)]['ideal_identity'];pattern=c['metadata'].get('pattern','unknown')
        if c['private_evaluation']['intent_id'] not in ep['retained_ids']:dropped[pattern]+=1
    result['cases'][regime]={'total':len(cases),'truth_dropped':sum(dropped.values()),'dropped_by_pattern':dict(dropped)}
    result['summary'][regime]=data['summary']+system['summary']
    lines.extend([f'## {regime}','',f"90% 截断删除实际真值候选：{sum(dropped.values())}/{len(cases)} 个场景（类型：{dict(dropped)}）。这只是事后评分审计，策略不访问真值。",'',
                  '| 策略 | 成功 | 误执行 | 暂缓或未执行 | 提问总次数（均次） |','|---|---:|---:|---:|---:|'])
    for s in data['summary']+system['summary']:
        n=s['n'];lines.append(f"| {s['policy']} | {s['success']}/{n} ({s['success']/n:.2%}) | {s['wrong']}/{n} ({s['wrong']/n:.2%}) | {s['not_executed']}/{n} ({s['not_executed']/n:.2%}) | {s['questions']}（{s['questions']/n:.3f}次） |")
    lines.append('')
    for a,b in comparisons:
        family=defaultdict(list);won=lost=0
        for k,ps in grouped.items():
            x,y=ps[a],ps[b]; delta=int(x['success'])-int(y['success']);family[x['case_group']].append(delta)
            won+=delta==1;lost+=delta==-1
        if len(family)!=12 or len({len(v) for v in family.values()})!=1:raise ValueError('Unexpected cluster structure')
        vals=[sum(v)/len(v) for _,v in sorted(family.items())];diff=sum(vals)/len(vals);lo,hi=interval(vals)
        row={'regime':regime,'a':a,'b':b,'success_difference':diff,'conditional_95_ci':[lo,hi],
             'family_wins':sum(v>0 for v in vals),'family_losses':sum(v<0 for v in vals),'family_ties':sum(v==0 for v in vals),
             'case_trial_wins':won,'case_trial_losses':lost};result['comparisons'].append(row)
        lines.append(f"- {a} − {b}：成功率差 {diff*100:+.2f} 个百分点，条件95%区间 [{lo*100:+.2f}, {hi*100:+.2f}]；{row['family_wins']}族胜/{row['family_losses']}族负/{row['family_ties']}族平；逐回放胜{won}、负{lost}。")
    lines.append('')
lines+=['## 注意','',
 '这些场景族由已用模板生成且真值等权枚举，和候选先验不一定一致；重复10次不是2600个独立受试者。bootstrap 仅描述12个人造族的组内敏感性，不支持真实总体显著性或论文性能排序。',
 '中/重噪匹配条件原系统使用与环境一致的公开通道，属 oracle 已知；mismatch 中策略使用中噪估计而环境是重噪，两者分别存储。',
 '同目标同种子同问题共享随机数；选择不同问题时模拟回答各自采样。6秒为声明交互预算，非真人延时；运行时间由并发单次测量，只供审计。',
 '原系统可使用多值问题及暂缓；更高完成率无法证明来自某一机制。请报告严重噪声中一轮成功率低于理想论文启发控制的情况，以及相对较低误执行与增加的暂缓。']
(folder/'project_vs_migu.analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
(folder/'project_vs_migu.analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines))
