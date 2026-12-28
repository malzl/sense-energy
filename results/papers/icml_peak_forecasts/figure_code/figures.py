"""Recreate manuscript figures from the accompanying panel and CDF summaries."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
base=Path(__file__).resolve().parent
out=base.parent/'figures'
out.mkdir(exist_ok=True)
df=pd.read_csv(base/'panels.csv')
assert df.weeks.sum()==2699 and df.scalar.sum()==428 and df.conflict_free.sum()==312
ink='#172F43'; teal='#00786C'; ochre='#B74816'; violet='#665296'; slate='#425B71';grid='#D7DFE3'
plt.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','axes.labelsize':8.3,
 'pdf.fonttype':42,'axes.spines.top':False, 'axes.spines.right':False,
 'axes.edgecolor':'#8496A0','axes.linewidth':.6,'text.color':ink,
 'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.5,
 'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6,
 'axes.axisbelow':True,'legend.frameon':False, 'legend.fontsize':8,'legend.handlelength':1.5})
def save(f,name):
    f.savefig(out/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
    plt.close(f)
def title(ax,t):
    ax.set_title(t,fontsize=8.5,fontweight='bold',loc='left',pad=6)
def hax(ax,labels=False):
    ax.set_yticks(y,df.label if labels else ['']*7)
    ax.set_ylim(6.52,-.52)
    ax.tick_params(axis='y',length=0,pad=4)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x',color=grid,linewidth=.55)
    ax.axhline(4.5,ls='--',lw=.65,c='#A0B1BB')
def key(col,name,ls='-'):
    return Line2D([],[],c=col,lw=1.6,label=name,ls=ls)

f=plt.figure(figsize=(3.25,1.66))
v=np.array([[2,7,2,4,6,8,10],[7,2,7,8,10,9,8]])
for i in range(2):
    a=f.add_axes([.142+.455*i,.236,.38,.612])
    z=v.copy()
    if i: z[:,1]=v[::-1,1]
    assert (np.abs(np.diff(z)).max(1)==[5,2][i]).all()
    assert np.array_equal(np.sort(v,0),np.sort(z,0))
    a.axhspan(8,10.6,color='#DCEEEA',lw=0)
    a.axhline(8,c=teal,ls=(0,(3,2)),lw=.8)
    a.axvspan(1.63,2.37,color='#F9E2C8',lw=0)
    for k,color in enumerate([slate,ochre]):
        a.plot(range(1,8),z[k],c=color,marker=['o','s'][k],mec='white',mew=.35,ms=3.6,lw=1.35)
    a.set(xlim=(.76,7.24),ylim=(0,10.6),xticks=[1,2,3,4,5,6,7],yticks=[0,2,4,6,8,10])
    a.tick_params(labelsize=7.6,pad=1.8)
    if i: a.set_yticklabels([])
    else:a.set_ylabel('Demand (MW)',labelpad=1.1,fontsize=8)
    title(a,['a   Original','b   Revised'][i])
f.text(.557,.017,'Hour',ha='center')
save(f,'example')

y=np.arange(7)
f=plt.figure(figsize=(6.75,2.35))
a=f.add_axes([.164,.211,.375,.664])
hax(a,True)
title(a,'a   Change in ramp CRPS')
a.axvline(0,c=slate,lw=.9)
a.errorbar(df.versus,y,xerr=[df.versus-df.free_lo,df.free_hi-df.versus],fmt='D',ms=4.8,
          c=teal,mec='white',mew=.55,elinewidth=1.4,capsize=2.7,zorder=3)
a.set(xlim=(-.16,.295),xticks=[-.1,0,.1,.2])
a.set_xlabel('Constrained minus unrestricted (points)',labelpad=3)
b=f.add_axes([.596,.211,.384,.664])
hax(b)
title(b,'b   Change of schedule')
b.barh(y,df.changed,height=.48,color='#F1C4A7')
b.barh(y,df.strict,height=.48,color=ochre)
for i,n in enumerate(df.changed):
    b.text(n+1.15,i,f'{n:.1f}',va='center',fontsize=7.6)
b.set(xlim=(0,68),xticks=[0,20,40,60])
b.set_xlabel('Unrestricted forecast (% of cases)',labelpad=3)
save(f,'decisions')

f=plt.figure(figsize=(6.75,2.78))
a=f.add_axes([.076,.298,.365,.592])
title(a,'a   One weekly forecast in Texas')
d=pd.read_csv(base/'ercot_example.csv')
v=d.iloc[(d.scalar-d.upper).argmax()]
assert np.isclose(v.scalar-v.upper,.06935260935)
a.grid(axis='y',lw=.55,color=grid)
a.fill_between(d.percent,d.upper*100,np.maximum(d.upper,d.scalar)*100,step='post',color='#EDB79A')
for what,col,ls in [('revised',teal,'-'),('upper',slate,'--'),('scalar',ochre,'-')]:
    a.step(d.percent,100*d[what],where='post',lw=1.45,color=col,ls=ls)
a.set(ylim=(58,102),xlim=(12,17.4),xticks=[12,13,14,15,16,17],yticks=[60,70,80,90,100])
a.set_ylabel('Cumulative probability (%)',labelpad=2)
a.set_xlabel('Ramp (% of recent mean demand)',labelpad=2)
a.vlines(v.percent,v.upper*100,v.scalar*100,colors=ink,lw=1)
a.annotate('6.9 points',xy=(v.percent,92.4),xytext=(14.45,69),ha='center',fontsize=8,
           arrowprops=dict(arrowstyle='->',color=ink,linewidth=.75,shrinkB=1))
b=f.add_axes([.648,.298,.33,.592])
title(b,'b   Incompatible forecasts')
hax(b,True)
for j,(source,big,col,pale) in enumerate([('scalar','scalar_over_5',ochre,'#F0BEA0'),('conflict_free','free_over_5',violet,'#CFC6E5')]):
    b.barh(y+(j-.5)*.346,100*df[source]/df.origins,height=.3,color=pale)
    b.barh(y+(j-.5)*.346,100*df[big]/df.origins,height=.3,color=col)
b.set(xlim=(0,81),xticks=[0,20,40,60,80])
b.set_xlabel('Share of cases (%)',labelpad=2)
f.legend(handles=[key(teal,'Constrained'),key(slate,'Upper bound','--'),key(ochre,'Separate ramp')],loc='lower left',bbox_to_anchor=(.006,.018),ncol=3,fontsize=7.6,columnspacing=1.0,handletextpad=.45,borderaxespad=0)
f.legend(handles=[Patch(color=ochre,label='Separate ramp'),Patch(color=violet,label='Unrestricted')],loc='lower right',bbox_to_anchor=(.998,.018),ncol=2,fontsize=7.6,columnspacing=1.,handletextpad=.45,borderaxespad=0)
save(f,'compatibility')

r=pd.read_csv(base/'scores.csv').merge(pd.read_csv(base/'ramp_means.csv'),on='task',validate='one_to_one')
assert len(r)==12
two=pd.concat([pd.read_csv(base/s) for s in ['site_rule.csv','portugal_rule.csv']]).query('method=="twice" and ref=="history"')
refs=pd.concat([pd.read_csv(base/'two_pass.csv').query('ref=="twice" and metric=="ramp"')[['task','ref_mean']].rename(columns={'ref_mean':'expected'}),two[['task','mean']].rename(columns={'mean':'expected'})])
np.testing.assert_allclose(r.twice_crps,r.merge(refs,on='task').expected)
f=plt.figure(figsize=(6.75,2.95))
y=np.arange(12)
xx=f.add_axes([.199,.263,.335,.616])
zz=f.add_axes([.612,.263,.36,.616])
for n,ax in enumerate([xx,zz]):
    ax.spines['left'].set_visible(False)
    ax.set_yticks(y,labels=r.label if not n else ['']*12)
    ax.set_ylim(11.55,-.55)
    ax.tick_params(axis='y',length=0,labelsize=7.65)
    ax.grid(axis='x',color=grid,linewidth=.55)
    for k in [6.5,9.5]:ax.axhline(k,ls='--',c='#9BB2BD',lw=.72)
    ax.axvline(0,c=slate,lw=.8)
for ax,t,lim,ticks,label in [(xx,'a   Mean ramp error',(-32,35),[-30,-20,-10,0,10,20,30],'Difference from observed mean (%)'),(zz,'b   Change in ramp CRPS',(-50,39),[-40,-20,0,20],'Change from original forecast (%)')]:
    title(ax,t)
    ax.set_xlim(lim)
    ax.set_xticks(ticks)
    ax.set_xlabel(label,labelpad=2)
for i,(k,name,col,m) in enumerate([('historical','Original',slate,'|'),('twice','Two smoothing passes',violet,'s'),('fixed','Fitted mixture',teal,'o')]):
    q=100*(r[k]/r.observed-1)
    assert min(q)>=-32 and max(q)<35
    xx.scatter(q,y+[-.12,-.12,.13][i],s=[31,16,19][i],marker=m,color=col,label=name,lw=1.5 if i==0 else .45,
               edgecolor=None if i==0 else 'white',zorder=4)
    if i:
        score=100*(r[['','twice_crps','score_fixed'][i]]/r.score_history-1)
        zz.scatter(score,y+[-.12,-.12,.13][i],s=16 if i==1 else 19,marker=m,color=col,lw=.45,edgecolor='white',zorder=4)
f.legend(*xx.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.55,.006),ncol=3,fontsize=8,handletextpad=.1,columnspacing=1.8,borderaxespad=0)
save(f,'transfer')
