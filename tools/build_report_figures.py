from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib import font_manager

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'report_assets'
OUT.mkdir(parents=True, exist_ok=True)
font = 'Microsoft YaHei' if any(f.name == 'Microsoft YaHei' for f in font_manager.fontManager.ttflist) else 'SimHei'
plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})

def box(ax, xy, wh, title, subtitle, color, edge, dash=False):
    x,y=xy; w,h=wh
    patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.025',
                         linewidth=1.2,edgecolor=edge,facecolor=color,linestyle='--' if dash else '-')
    ax.add_patch(patch)
    ax.text(x+w/2,y+h*.67,title,ha='center',va='center',fontsize=16,color='#17283A',weight='bold')
    ax.text(x+w/2,y+h*.30,subtitle,ha='center',va='center',fontsize=12,color='#52657A',linespacing=1.35)

def arrow(ax, start, end, dashed=False):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=12,linewidth=1.3,
                                 color='#6B7E91',linestyle='--' if dashed else '-'))

fig, ax = plt.subplots(figsize=(12,5.5))
fig.subplots_adjust(left=.03,right=.97,top=.96,bottom=.04)
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.02,.96,'本地已实现：语音理解、场景校验与澄清决策',fontsize=15,color='#244D70',weight='bold')
blue='#EDF4FA'; edge='#85AAC8'
box(ax,(.03,.68),(.245,.18),'语音输入','录音或 WAV',blue,edge)
box(ax,(.375,.68),(.245,.18),'语音识别','离线中文 ASR',blue,edge)
box(ax,(.72,.68),(.245,.18),'意图解析','对象与目标候选',blue,edge)
box(ax,(.03,.39),(.245,.18),'场景状态','棋盘视觉候选、可靠性检查','#F2F6F1','#A5BCA4')
box(ax,(.375,.39),(.245,.18),'澄清决策','回答通道与任务风险',blue,edge)
box(ax,(.72,.39),(.245,.18),'交互输出','追问、暂缓或候选任务',blue,edge)
box(ax,(.72,.085),(.245,.20),'KUAVO 抓放','真实位姿标定与\n执行结果验证待完成','#FAF8F2','#BFAF82',True)
arrow(ax,(.285,.77),(.36,.77));arrow(ax,(.63,.77),(.705,.77))
arrow(ax,(.285,.48),(.36,.48));arrow(ax,(.63,.48),(.705,.48))
arrow(ax,(.84,.665),(.62,.585));arrow(ax,(.84,.38),(.84,.30),True)
ax.text(.03,.17,'虚线：尚未完成的真机任务链\n棋盘：用于验证方法的场景',fontsize=12,color='#69798A',linespacing=1.6)
for ext in ['png','svg']: fig.savefig(OUT / ('system_flow.'+ext),dpi=250,bbox_inches='tight')
plt.close(fig)

fig,ax=plt.subplots(figsize=(10.2,4.3))
fig.subplots_adjust(left=.19,right=.94,top=.83,bottom=.22)
names=['直接采用最高候选','固定复述','理想回答规划对照','回答通道积分决策']
success=[240,290,365,415]; wrong=[200,25,39,19]; withheld=[0,125,36,6]; totals=440
colors=['#337DA6','#D8795B','#D7DEE5']
left=[0.]*len(names)
for values,label,color in zip([success,wrong,withheld],['符号成功','错误执行','未执行'],colors):
    vals=[100*v/totals for v in values]
    ax.barh(range(len(names)),vals,left=left,height=.5,label=label,color=color)
    for i,(v,lv,n) in enumerate(zip(vals,left,values)):
        if v>=4:
            text = f'{n}（{v:.1f}%）' if v >= 12 else f'{v:.1f}%'
            ax.text(lv+v/2,i,text,va='center',ha='center',fontsize=9.3 if v >= 12 else 8,
                    color='white' if label!='未执行' else '#314357')
    left=[a+b for a,b in zip(left,vals)]
ax.invert_yaxis();ax.set_yticks(range(len(names)),names);ax.set_xlim(0,100);ax.set_xlabel('占全部回放次数的比例（%）');ax.set_xticks([0,20,40,60,80,100]);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
for s in ax.spines.values():s.set_visible(False)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False,fontsize=9.5)
fig.text(.19,.045,'合成符号回放：44 个冻结场景 × 10 次；澄清预算为模拟 6 秒；非真实机器人或论文对比。',fontsize=9,color='#667789')
for ext in ['png','svg']: fig.savefig(OUT / ('synthetic_comparison.'+ext),dpi=250,bbox_inches='tight')
plt.close(fig)
print('Saved:',OUT)
