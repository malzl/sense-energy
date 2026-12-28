"""Aggregate four-fold forecasts. Never pool repeated predictions into an ensemble."""
import argparse
import numpy as np
import pandas as pd
from bolt import OUT, TIMES, MODES, STEPS

def summary(files,complete=True):
    data=pd.concat([pd.read_csv(x) for x in files],ignore_index=True)
    if complete:
        assert data.seed.unique().size==3 and len(data)==2*4*3*4*3*2*4*4
    rows=[]
    cells=[]
    choices=[]
    for (src,mode,seed,ep),g in data.groupby(['source','mode','seed','epoch']):
        key=dict(source=src,mode=mode,seed=seed,epoch=ep)
        assert len(g)==4*2*4*4
        for cond,mul in [(True,3),(False,1)]:
            check=g[g.used==cond].groupby(['assigned','evaluated']).n.sum()
            assert (check==dict(sense=403,uci=480)[src]*mul).all()
        def mat(used):
            f=g[g.used==used].copy()
            f['total']=f.n*f.crps
            q=f.groupby(['assigned','evaluated'])[['n','total']].sum()
            return (q.total/q.n).unstack().loc[list(TIMES),list(TIMES)].to_numpy()
        seen=mat(True)
        out=mat(False)
        diff=out-seen
        for i,j in np.ndindex(4,4):
            cells.append(dict(**key,assigned=TIMES[i],evaluated=TIMES[j],used=seen[i,j],withheld=out[i,j],
                benefit=diff[i,j]))
        if ep==max(STEPS):
            assert (g.groupby(['fold','evaluated']).later.nunique()==1).all()
            later=g.drop_duplicates(['fold','evaluated']).groupby('evaluated').later.mean().loc[list(TIMES)].to_numpy()
        else:
            later=np.full(4,np.nan)
        diag=diff.diagonal().mean()
        other=diff[~np.eye(4,dtype=bool)].mean()
        gain=lambda y:100*(1-y[-1]/y[0])
        rows.append(dict(**key,diag=diag,other=other,gap=diag-other,used=seen.mean(),withheld=out.mean(),
                later=later.mean(),early=later[0],midnight=later[-1],update=gain(later),
                used_gain=gain(seen.mean(0)),withheld_gain=gain(out.mean(0))))
        for i in [-1,0,1,2,3]:
            w=np.full(4,.25) if i<0 else np.eye(4)[i]*.6+.1
            r=w@seen
            t=w@out
            choices.append(dict(**key,share='equal' if i<0 else TIMES[i],used=TIMES[r.argmin()],
                   withheld=TIMES[t.argmin()],used_update=gain(r),withheld_update=gain(t),
                   change=gain(t)-gain(r),later=TIMES[later.argmin()] if ep==max(STEPS) else None,
                   regret=100*(t[r.argmin()]/t.min()-1)))
    tab=pd.DataFrame(rows)
    means=tab.drop(columns='seed').groupby(['source','epoch','mode']).mean().reset_index()
    matrix=pd.DataFrame(cells).drop(columns='seed').groupby(
        ['source','epoch','mode','assigned','evaluated']).mean().reset_index()
    if complete:
        for name,f in [('rates',tab),('means',means),('cells',matrix),('choices',pd.DataFrame(choices))]:
            f.to_csv(OUT.parent/f'bolt_{name}.csv',index=False)
    print(means[means.epoch==16].round(3).to_string(index=False))
    if complete:
        print(pd.DataFrame(choices).query("epoch==16 and share=='16:30'").round(2).to_string(index=False))
    return means,matrix

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    summary(sorted(OUT.glob('*.csv')),not args.partial)

