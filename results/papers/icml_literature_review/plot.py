"""Generate the brief figure from aggregate summaries."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9.2,
                     'axes.spines.right': False,'axes.spines.left':False,'axes.spines.top':False,
                     'axes.spines.bottom':False,'axes.labelcolor':'#324659','xtick.color':'#46596a',
                     'ytick.color':'#203446'})
ink,teal,amber,grey='#182f41','#007d75','#b84d23','#546578'
fig=plt.figure(figsize=(7.1,2.38))
a,b=fig.add_axes([.16,.22,.355,.545]),fig.add_axes([.635,.22,.335,.545])
panels=['sites','portugal_original','ontario','brazil']
for i,t in enumerate(panels):
    df=pd.read_csv(Path('results')/(t+'.csv')).set_index(['method','quantity'])
    pos=3-i
    d=df.loc['joint']
    narrow,wide=(d.loc['capacity_'+key,'estimate'] for key in ['narrow','wide'])
    a.plot([wide,narrow],[pos]*2,color='#bccbd0',lw=2,zorder=1)
    for x,c,m,h,s in [(wide,teal,'s','right',-0.8),(narrow,amber,'o','left',.8)]:
        a.plot(x,pos,marker=m,ms=6.2,mec='white',mew=.7,color=c,zorder=3)
        a.text(x+s,pos,f'{x:.1f}',color=c,ha=h,va='center',fontsize=8.8)
    est,lo,hi=-d.loc['capacity_wide_minus_narrow',['estimate','high','low']].to_numpy(float)
    b.errorbar(est,pos,xerr=[[est-lo],[hi-est]],fmt='o',ms=5.8,elinewidth=1.5,color=ink,capsize=2,capthick=1.25,zorder=3)
    b.text(hi+.6,pos,f'{est:+.1f}',ha='left',va='center',fontsize=8.8,color=ink)
for ax in [a,b]:
    ax.set_ylim(-.5,3.5)
    ax.set_yticks(range(4))
    ax.set_yticklabels(['Brazil','Ontario','Portugal','SENSE'] if ax is a else [])
    ax.tick_params(length=0,pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e5ebee',linewidth=.65)
    ax.grid(axis='x',color='#e5ebee',linewidth=.65)
a.set(xlim=(0,20),xticks=[0,5,10,15,20])
b.set(xlim=(-6,18),xticks=[-5,0,5,10,15])
a.axvline(10,ls=(0,(3,2)),lw=1,c=grey,zorder=1)
b.axvline(0,ls=(0,(3,2)),lw=1,c=grey,zorder=1)
fig.text(.008,.91,'a    Weeks above the limit (%)',weight='bold',color=ink,fontsize=10.4)
fig.text(.581,.91,'b    Narrow minus wide (pp)',weight='bold',color=ink,fontsize=10.4)
fig.legend([Line2D([],[],c=amber,marker='o',lw=0,ms=6),Line2D([],[],c=teal,marker='s',lw=0,ms=6)],
           ['Narrow spread','Wide spread'],bbox_to_anchor=(.00,.895),loc='upper left',ncol=2,fontsize=8.8,frameon=False,borderpad=0,handlelength=1,handletextpad=.4,columnspacing=1.3,labelcolor=ink)
fig.text(.582,.8,'Paired 95% intervals',color=grey,fontsize=8.8)
fig.text(.16,.015,'Nominal frequency of 10%',color=grey,fontsize=8.2,ha='left')
fig.text(.635,.015,'No difference at zero',color=grey,fontsize=8.2,ha='left')
fig.savefig('spread.pdf',metadata={'Title':'Reliability by forecast spread','Creator':'Matplotlib'})
