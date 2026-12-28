"""Confirm how many rank changes repeat across calendar periods, with common dates."""
from windows import OUT, specs, candidates
from analysis import ARMS, metrics,cases
import numpy as np
import pandas as pd

def analyse(d,how):
    table=[]
    for spec in specs().itertuples():
        f=d[d.task==spec.task_name]
        cut=spec.num_windows//2
        # Both periods must be dated consistently across all scored series.
        ts=f.groupby('window').start
        same=ts.nunique().max()==1 and ts.first().is_monotonic_increasing and ts.first().is_unique
        ok=same and (f.window<cut).any() and (f.window>=cut).any()
        assert spec.horizon<=spec.window_step_size
        def margin(f):
            v=metrics(f,how,'CRPS')
            return np.log(v[1]/v[0])
        val=margin(f)
        if ok:
            a,b=margin(f[f.window<cut]),margin(f[f.window>=cut])
        for k,key in enumerate(ARMS[1:],1):
            t=dict(task=spec.task_name,source=spec.family,flag=spec.flag,arm=key,
                eligible=ok,weighting=how,full_native=val[0],full_alt=val[k],flip=val[0]*val[k]<0)
            if ok:
                t.update(first_native=a[0],first_alt=a[k],last_native=b[0],last_alt=b[k],
                  first_flip=a[0]*a[k]<0,last_flip=b[0]*b[k]<0,repeat_flip=(a[0]*a[k]<0 and b[0]*b[k]<0 and a[0]*b[0]>0))
            table.append(t)
    return pd.DataFrame(table)

if __name__=='__main__':
    d=cases(256)
    x=pd.concat([analyse(d,how) for how in ['natural','column']])
    x.to_csv(OUT/'analysis_256/calendar.csv',index=False)
    counts=x[x.eligible].copy()
    cols=['flip','first_flip','last_flip','repeat_flip']
    counts[cols]=counts[cols].astype(int)
    print(counts.groupby(['weighting','arm'])[cols].sum())
    print(x[(x.weighting=='natural')&(x.arm=='repeat3')&(x.repeat_flip==True)].task.tolist())

