"""Vector figures. Only the illustrative trajectory is synthetic."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from joint import solve
from transport import minimum,ramp
out=Path(sys.argv[1]).resolve()
import os
os.chdir(Path(__file__).resolve().parent)
out.mkdir(exist_ok=True,parents=True)
raw='#505E75'; corrected='#007D75'; amber='#C15527'; grid='#DDE4E7'; ink='#192734'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.4,'axes.titleweight':'bold',
 'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#98A4AE',
 'axes.labelcolor':ink,'axes.labelpad':2,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
 'axes.linewidth':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.2,'ytick.major.pad':2.2,
 'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':7.6,'legend.handletextpad':.4,'legend.columnspacing':1.4,'pdf.fonttype':42})
def save(f,name):
    f.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})
    plt.close(f)
def key(col,name,mark):
    return Line2D([],[],label=name,color=col,marker=mark,mec=col,mfc='white' if mark=='o' else col,markersize=4,lw=1.2)
x=np.array([.65,.62,.65,.95,1.12,1.20,1.16,1.04,.94,.75,.66,.57,.60,.72])
m=minimum(x)
z,a,r=solve(x,m,m+.08,.40)
q=minimum(z)
d=np.maximum(0.,x-m)
assert np.allclose(d,np.maximum(0.,z-q)) and np.isclose(r,.08)
h=np.arange(1,15)
f,(ax,bx)=plt.subplots(2,1,figsize=(3.25,2.52),gridspec_kw={'height_ratios':[2.15,1]})
f.subplots_adjust(left=.151,right=.97,bottom=.158,top=.81,hspace=.46)
ax.set_title('a   Demand and required capacity',pad=5)
for w,level,col,mark,lab in [(x,m,raw,'o','Original'),(z,q,corrected,'s','Revised')]:
    ax.plot(h,w,color=col,marker=mark,ms=3.4 if w is x else 2.5,mfc='white' if mark=='o' else col,lw=1.25,zorder=3)
    ax.hlines(level,.65,14.4,lw=.9,colors=col,linestyles='--')
    ax.text(13.95,level+(.03 if w is z else -.04),f'{level:.2f}',va='bottom' if w is z else 'top',ha='right',color=col,fontsize=7.6)
ax.set(xticks=[],yticks=[.6,.9,1.2],ylabel='Power',xlim=(.65,14.4),ylim=(.49,1.37))
bx.set_title('b   Discharge at the limit',pad=4)
bx.bar(h,d,color=amber,width=.68)
bx.set(xlim=(.65,14.4),ylim=(0,.2),yticks=[0,.1,.2],xticks=[1,3,5,7,9,11,13],ylabel='Power',xlabel='Hour')
f.legend(handles=[key(raw,'Original','o'),key(corrected,'Revised','s')],loc='upper center',ncol=2,bbox_to_anchor=(.56,1.019))
save(f,'example')
f,ax=plt.subplots(1,3,figsize=(6.75,2.35),gridspec_kw={'width_ratios':[1.25,1,1]})
f.subplots_adjust(left=.125,right=.99,top=.78,bottom=.19,wspace=.37)
a=ax[0]
a.set_title('a   Limit exceeded',pad=6)
a.axvline(10,ls='--',color=amber,lw=1)
labels=['Northwest','Northeast','Ottawa','East','Toronto','Essa','Southwest','Niagara','West','North','Northeast','South','SE and CW']
for t,j in [('ontario',0),('brazil',10)]:
    frame=pd.read_csv('comparisons/'+t+'_regions.csv')
    y=j+np.arange(len(frame))
    x0=frame.native_limit_above90
    x1=frame.local_limit_above90
    a.hlines(y,x1,x0,color='#9CAFB6',lw=1.1)
    a.scatter(x0,y,color='white',s=14,edgecolors=raw,zorder=3)
    a.scatter(x1,y,color=corrected,s=11,marker='s',zorder=3)
    b=ax[1 if j==0 else 2]
    b.set_title('b   Ontario' if j==0 else 'c   Brazil',pad=6)
    b.axhline(0,color=amber,ls='--',lw=1)
    frame=pd.read_csv('transfer/'+t+'_scores.csv',index_col=0)
    for k,color,marker in [('native',raw,'o'),('local',corrected,'s')]:
        v=[frame.loc[k,'limit_above'+str(p)]-(100-p) for p in [50,80,90,95]]
        b.plot(np.arange(4),v,color=color,marker=marker,mfc='white' if marker=='o' else color,ms=4,lw=1.25)
    b.set(ylim=(-4,19),yticks=[0,5,10,15],xticks=range(4),xticklabels=['50','80','90','95'],xlabel='Forecast percentile',xlim=(-.28,3.28))
    b.grid(axis='y',color=grid,lw=.5)
ax[1].set_ylabel('Excess frequency (pp)')
a.set(yticks=[*range(9),*range(10,14)],yticklabels=labels,xticks=[5,10,15,20,25],xlabel='Weeks above limit (%)',xlim=(4,25),ylim=(13.55,-.55))
a.tick_params(axis='y',labelsize=7.1,length=0)
a.axhline(9,color=grid,lw=.7)
f.legend(handles=[key(raw,'PathFM','o'),key(corrected,'Revised capacity','s'),Line2D([],[],lw=1,ls='--',color=amber,label='Nominal frequency')],loc='upper center',ncol=3,bbox_to_anchor=(.53,1.025))
save(f,'regional')
f,ax=plt.subplots(1,3,figsize=(6.75,2.0))
f.subplots_adjust(left=.145,right=.99,top=.745,bottom=.24,wspace=.32)
for j,(measure,label,ticks) in enumerate([('limit','a   Required capacity',[-1.5,-1,-.5,0,.5]),('ramp','b   Largest ramp',[-2,-1.5,-1,-.5,0]),('hour','c   Hourly demand',[-.9,-.6,-.3,0,.3])]):
    a=ax[j]
    a.set_title(label,pad=6)
    a.axvline(0,color='#899AA5',lw=.8)
    for i,t in enumerate(['sites','portugal_additional','ontario','brazil']):
        p=pd.read_csv('joint_out/'+t+'_paired.csv')
        for k,ref,col,mark in [(0,'native',corrected,'s'),(1,'affine',amber,'o')]:
            v=p[(p.reference==ref)&(p.measure==measure)].iloc[0]
            a.errorbar(v['mean'],i+.16*(2*k-1),xerr=[[v['mean']-v.low],[v.high-v['mean']]],fmt=mark,color=col,mfc=col if k==0 else 'white',ms=4,elinewidth=1.1,capsize=1.7)
    a.set(yticks=range(4),ylim=(3.47,-.5),yticklabels=['Clinical sites','Portugal','Ontario','Brazil'] if j==0 else [],xticks=ticks,xlim=(ticks[0]-.29*(ticks[1]-ticks[0])-.05,ticks[-1]+.17))
    a.grid(axis='y',lw=.6,color=grid)
    a.tick_params(axis='x',labelsize=7.35)
f.text(.565,.013,'Difference in CRPS (points of recent mean demand)',ha='center')
f.legend(handles=[key(corrected,'Joint revision minus PathFM','s'),key(amber,'Joint revision minus affine correction','o')],ncol=2,loc='upper center',bbox_to_anchor=(.54,1.028))
save(f,'paired')
from matplotlib.patches import Patch
f,(l,r)=plt.subplots(1,2,figsize=(6.75,1.91),gridspec_kw={'width_ratios':[1.4,1]})
f.subplots_adjust(left=.14,right=.986,top=.81,bottom=.39,wspace=.31)
cols=[corrected,'#D6DEE5',amber]
l.set_title('a   Change in the chosen schedule',pad=6)
r.set_title('b   Mean change in reduction',pad=6)
r.axvline(0,color='#899AA5',lw=.8)
for i,t in enumerate(['ontario','brazil','sites']):
    df=pd.read_csv('decisions_out/'+t+'_paired.csv')
    v=df[(df.method=='reweight')&(df.reference=='native')].iloc[0]
    b=0
    for value,color in zip([v.win_pct,v.changed_pct-v.win_pct-v.loss_pct,v.loss_pct],cols):
        l.barh(i,value,left=b,height=.65,color=color)
        if value>8:l.text(b+value*.5,i,f'{value:.1f}',ha='center',va='center',fontsize=7.6)
        b+=value
    l.text(b+1.4,i,f'{b:.1f}',va='center',fontsize=7.5)
    r.errorbar(v.gain_diff,i,xerr=[[v.gain_diff-v.gain_diff_low],[v.gain_diff_high-v.gain_diff]],fmt='o',ms=4,color=raw,capsize=2,elinewidth=1.2)
l.set(yticks=range(3),yticklabels=['Ontario','Brazil','Clinical sites'],xlim=(0,57),xticks=[0,10,20,30,40,50],ylim=(2.6,-.6),xlabel='Share of all weeks (%)')
r.set(yticks=range(3),yticklabels=[],ylim=(2.6,-.6),xlim=(-.34,.26),xticks=[-.3,-.2,-.1,0,.1,.2],xlabel='Points of recent mean demand')
r.grid(axis='y',color=grid,lw=.6)
f.legend(handles=[Patch(color=c,label=t) for c,t in zip(cols,['Larger reduction','Same reduction','Smaller reduction'])],loc='lower center',ncol=3,bbox_to_anchor=(.56,-.025))
save(f,'schedules')
