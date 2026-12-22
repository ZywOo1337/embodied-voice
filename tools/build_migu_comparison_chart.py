from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
folder=root/'outputs'/'paper_comparison_20261027'
labels=['无噪声','中等噪声','较强噪声','通道估计错配']
regimes=['clean','moderate','severe','mismatch']
models=['论文公式适配','项目策略 单轮','项目策略 最多三轮']
data=[]
for regime in regimes:
    base=json.loads((folder/f'migu_matched.{regime}.json').read_text(encoding='utf-8'))
    ours=json.loads((folder/f'consequence.{regime}.json').read_text(encoding='utf-8'))
    items=[next(x for x in base['summary'] if x['policy']=='ideal_identity'),*ours['summary']]
    data.append([100*x['success']/x['n'] for x in items])
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(10.4,4.8));fig.subplots_adjust(left=.09,right=.99,top=.85,bottom=.22)
x=np.arange(len(regimes));width=.23;colors=['#718498','#337da6','#6a947e']
for i,name in enumerate(models):
    values=[row[i] for row in data];bars=ax.bar(x+(i-1)*width,values,width,label=name,color=colors[i])
    for bar,v in zip(bars,values): ax.text(bar.get_x()+bar.get_width()/2,v+1,f'{v:.1f}',ha='center',va='bottom',fontsize=9)
ax.set_xticks(x,labels);ax.set_ylim(0,110);ax.set_ylabel('成功率（%）');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,fontsize=10)
for side in ['top','right']:ax.spines[side].set_visible(False)
fig.text(.09,.035,'同一批合成任务；论文公式适配为单轮二值问答，项目策略可使用多值问法和暂缓。\n匹配噪声时通道为已知条件；非作者完整系统、真人或实机测试。',fontsize=9,color='#536578')
out=root/'outputs'/'report_assets';out.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(out/f'migu_comparison.{ext}',dpi=250,bbox_inches='tight')
print(out/'migu_comparison.png')
