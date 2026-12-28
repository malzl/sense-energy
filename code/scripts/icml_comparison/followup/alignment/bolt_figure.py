"""Plot training versus evaluation times and check dose sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BASE=Path(__file__).resolve().parents[5]/'results/experiments/icml_comparison/followup/alignment'
DARK='#152D3F'
TIMES=['16:30','17:00','20:00','00:00']

def matrix(table,k):
    return table.pivot(index='assigned',columns='evaluated',values=k).loc[TIMES,TIMES].to_numpy()

def calculate(data):
    out=[]
    for (s,m,e),g in data.groupby(['source','mode','epoch']):
        b=matrix(g,'benefit')
        a=matrix(g,'used')
        c=matrix(g,'withheld')
        np.testing.assert_allclose(c-a,b)
        diag=np.diag(b).mean()
        rem=b[~np.eye(4,dtype=bool)].mean()
        def delta(q):
            return 100*(1-q[-1]/q[0])
        def spread(x):
            return np.ptp(x[:,:,None]-x[:,None,:],axis=0).max()
        # The largest change in a relative advantage across all possible
        # row weightings occurs at two vertices of the simplex.
        for share in [.25,.7,1.]:
            w=np.r_[share,np.repeat((1-share)/3,3)]
            seen,withheld=w@a,w@c
            out.append(dict(source=s,mode=m,epoch=e,weight_1630=share,assigned=diag,others=rem,
                difference=diag-rem,largest_margin_change=spread(b),
                used_gain=delta(seen),withheld_gain=delta(withheld),understatement=delta(withheld)-delta(seen),
                used_best=TIMES[seen.argmin()],withheld_best=TIMES[withheld.argmin()]))
    return pd.DataFrame(out)

def plot(data):
    df=data[data.epoch==16]
    dm=LinearSegmentedColormap.from_list('teal',['#F7FAF9','#CEE9E8','#7FC4BD','#218883','#084452'])
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.labelcolor':DARK,
                         'axes.titlecolor':DARK,'ytick.color':DARK,'xtick.color':DARK,
                         'text.color':DARK,'pdf.fonttype':42})
    fig,ax=plt.subplots(2,2,figsize=(8.5,5.9))
    fig.subplots_adjust(left=.147,right=.865,top=.866,bottom=.154,hspace=.22,wspace=.31)
    for i,(src,region) in enumerate([('sense','SENSE'),('uci','Portugal')]):
        for j,(mode,title) in enumerate([('issue_lead','Forecast lead'),('target_clock','Time of day')]):
            a=ax[i,j]
            b=matrix(df[(df.source==src)&(df['mode']==mode)],'benefit')
            assert b.min()>=0 and b.max()<=4
            im=a.imshow(b,aspect='auto',vmin=0,vmax=4,cmap=dm)
            for x,y in np.ndindex(4,4):
                a.text(x,y,f'{b[y,x]:.2f}',ha='center',va='center',color='white' if b[y,x]>2.61 else DARK,
                       fontsize=10,weight='bold' if x==y else 'normal')
            for k in [.5,1.5,2.5]:
                a.axvline(k,color='white',lw=1.5)
                a.axhline(k,color='white',lw=1.5)
            for spine in a.spines.values():spine.set_visible(False)
            a.set_xticks(range(4),TIMES if i else ['']*4)
            a.set_yticks(range(4),TIMES)
            a.tick_params(axis='both',length=0,pad=6)
            a.set_title(chr(97+i*2+j)+'   '+region,loc='left',pad=6,fontsize=10.4,fontweight='bold')
            if i==0:a.text(.5,1.235,title,fontsize=12,weight='bold',transform=a.transAxes,ha='center')
    fig.text(.017,.512,'Issue time assigned during training',ha='center',va='center',rotation=90,fontsize=10)
    fig.text(.50,.055,'Issue time at evaluation',ha='center',fontsize=10)
    c=fig.colorbar(im,cax=fig.add_axes([.895,.154,.018,.712]),ticks=[0,1,2,3,4])
    c.outline.set_visible(False)
    c.ax.tick_params(length=2,color=DARK)
    c.set_label('Decrease in scaled CRPS on dates used for training',labelpad=9,fontsize=9.4)
    for ext in ['png','pdf']:
        fig.savefig(BASE/f'issue_times.{ext}',dpi=180,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    data=pd.read_csv(BASE/'bolt_cells.csv')
    stats=calculate(data)
    stats.to_csv(BASE/'bolt_effects.csv',index=False)
    print(stats[(stats.epoch==16)&(stats['mode'].isin(['target_clock','issue_lead']))].round(3).to_string(index=False))
    plot(data)

