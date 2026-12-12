"""Plot verified individual contrasts. See SUPPLEMENTARY_AUDIT_ZH.md for multiplicity."""
from pathlib import Path
import csv,json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
here=Path(__file__).parent
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC') if x in fonts)
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11})
p=json.loads((here/'protocol_update.json').read_bytes())
z={r['contrast']:r for r in p['rows'] if r['draws']==10000 and r['split']=='test2690'}
with (here/'exploratory26.csv').open(encoding='utf8') as stream:
    z.update({r['contrast']:r for r in csv.DictReader(stream) if r['draws']=='10000'})
blue='#18588B';teal='#007767';ink='#142E44';muted='#496072'
fig=plt.figure(figsize=(12.6,7.55),facecolor='white')
fig.text(.045,.916,'同样取七条证据，联合筛选的收益取决于对照',color=ink,fontsize=21,weight='bold')
fig.text(.045,.857,'test2690    /    2,690 个视频    /    CIDEr ×100    /    点为均差，横线为逐项 95% 配对区间',color=muted,fontsize=12)
for i,(db,title,color) in enumerate([('videoufo_full','VideoUFO FULL',blue),('msrvtt_orig','MSR-VTT',teal)]):
    left=.192+i*.404
    ax=fig.add_axes([left,.231,.276,.523])
    ax.set_xlim(-1.55,2.55); ax.set_ylim(-.55,5.55)
    ax.axvline(0,color='#667A88',lw=1.1,zorder=1)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis='x',color='#E0E8EC',lw=.8,zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontsize=14,pad=14,color=color,weight='bold')
    ax.tick_params(axis='both',length=0,labelcolor=muted,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
    labels=['F5 − 原句（7 条）','F5 − 原句（5 条）*','F5 − 整句预算','F5 − 随机双种子','F5 − 纯文本','F5 − 纯视觉']
    ax.set_yticks(range(5,-1,-1),labels if not i else ['']*6)
    keys=['4_'+db+'_k7',db+'_F57_vs_Original5','6_'+db+'_k7','5_'+db+'_k7','7_F3_'+db+'_k7','7_F4_'+db+'_k7']
    for y,key in zip(range(5,-1,-1),keys):
        d,l,u=(float(z[key][k]) for k in ['delta','lo','hi'])
        ax.errorbar(d,y,xerr=[[d-l],[u-d]],fmt='o',ms=7,capsize=4,capthick=1.6,elinewidth=2,color=color,zorder=3)
        ax.text(1.045,y,f'{d:+.4f}',ha='left',va='center',transform=ax.get_yaxis_transform(),color=ink,fontsize=11)
fig.text(.045,.109,'* 五条原句为新增探索对照。其余五行对应阶段性 CONF4–7。区间未经多重校正，不能据此判定整个检验族通过。',color=muted,fontsize=10.5)
fig.text(.045,.054,'来源    UARCap  170dfcc   ·   3e07336 复核原组摘要一致   ·   视频配对重抽 10,000 次   ·   固定各划分 IDF',color=muted,fontsize=10)
fig.savefig(here/'K7_EFFECTS.png',dpi=180)
if len(sys.argv)>1:fig.savefig(sys.argv[1],dpi=94)
