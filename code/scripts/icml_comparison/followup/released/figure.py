"""Plot score comparisons. All SENSE estimates are pooled over the panel."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from windows import OUT,BASE
import argparse

BLUE='#146497'
RED='#C85028'
DARK='#172F43'
GREY='#74818C'
LIGHT='#DBE2E9'
def plot(n):
    path=OUT/f'analysis_{n}'
    df=pd.read_csv(path/'tasks.csv').query("metric=='CRPS' and weighting=='natural'")
    gb=df.groupby(['arm','flag']).margin.mean()
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.labelcolor':DARK,'axes.titlecolor':DARK,
                         'ytick.color':DARK,'xtick.color':DARK,'text.color':DARK,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
    fig,ax=plt.subplots(1,2,figsize=(10.5,3.55))
    fig.subplots_adjust(left=.126,right=.973,top=.75,bottom=.24,wspace=.61)
    for a,title in zip(ax,['a   TimesFM 2.5 relative to TimesFM 3','b   Chronos-Bolt after continued training']):
        a.set_axisbelow(True)
        a.set_title(title,loc='left',pad=40,fontsize=10.6,fontweight='bold')
        a.spines['bottom'].set_color(GREY)
        a.grid(axis='x',color=LIGHT,linewidth=.7)
        a.tick_params(axis='y',length=0,pad=8)
        a.tick_params(axis='x',length=3,color=GREY)
    a=ax[0]
    a.axvline(0,color=DARK,linewidth=.85)
    legend=[]
    for status,col,dy,mark,label in [(True,RED,.105,'o','10 flagged tasks'),(False,BLUE,-.105,'s','90 other tasks')]:
        legend.append(Line2D([],[],marker=mark,color=col,lw=0,label=label,markersize=6))
        for i,k in enumerate(['native','repeat2','repeat3']):
            v=100*(1-np.exp(-gb[k,status]))
            y=2-i+dy
            a.plot([0,v],[y,y],c=col,lw=1.35)
            a.scatter(v,y,color=col,s=34,marker=mark,zorder=3)
            a.text(v+(1.35 if v>=0 else -1.35),y,f'{v:.1f}'.replace('-','−'),ha='left' if v>=0 else 'right',va='center',color=col,fontsize=8.5)
    a.legend(handles=legend,loc='lower left',bbox_to_anchor=(-.05,1.005),frameon=False,ncol=2,handletextpad=.1,columnspacing=1.05)
    a.set_xticks([-10,0,10,20,30])
    a.set_xlim(-16,35)
    a.set_ylim(-.48,2.48)
    a.set_yticks([2,1,0],['Original','Two copies','Three copies'])
    a.set_xlabel('Reduction in CRPS relative to TimesFM 3 (%)',labelpad=8)
    a=ax[1]
    legend=[]
    records=[]
    for src,col,marker,label in [('sense','#006B63','D','SENSE'),('uci','#75569E','^','Portugal')]:
        legend.append(Line2D([],[],marker=marker,color=col,lw=0,label=label,markersize=6))
        s=pd.read_csv(BASE/f'overlap/units_{src}.csv').query("metric=='crps' and kind=='gain_repeated'").set_index('arm')
        for i,k in enumerate(['frozen','disjoint','prefix','full']):
            r=s.loc[k]
            y=3-i+(.112 if src=='sense' else -.112)
            a.plot([r.low,r.high],[y,y],c=col,lw=1.45)
            a.scatter(r.estimate,y,color=col,s=33,marker=marker,zorder=3)
            a.text(r.high+1.25,y,f'{r.estimate:.1f}',va='center',color=col,fontsize=8.5)
            records.append(dict(panel=label,arm=k,estimate=r.estimate,low=r.low,high=r.high))
    a.set_xlim(15,62)
    a.set_ylim(-.5,3.5)
    a.set_yticks([3,2,1,0],['No further training','Other series,\nearlier dates','Same series,\nearlier dates','Same series,\nincluding test period'])
    a.legend(handles=legend,loc='lower left',bbox_to_anchor=(-.05,1.005),frameon=False,ncol=2,handletextpad=.1,columnspacing=1.3)
    a.set_xlabel('Reduction in CRPS with three copies (%)',labelpad=8)
    for typ in ['pdf','png']:
        fig.savefig(path/f'representation.{typ}',dpi=180,facecolor='white',metadata={'Creator':'matplotlib'})
    plt.close(fig)
    pd.DataFrame(records).to_csv(path/'control_figure.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=256)
    plot(p.parse_args().count)
