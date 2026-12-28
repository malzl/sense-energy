"""Sensitivity to using the same sample of paths for two statistics."""
import numpy as np
from transport import mapindex, quant

def split_check(tr,te,record):
    # Each date-series pair gets a fresh partition. Use both directions.
    rng=np.random.default_rng(413)
    def split(d):
        x=d['m']
        p=rng.permuted(x,axis=1)
        return np.array_split(p,2,axis=1)
    def spread(m):
        return quant(m,.9)-quant(m,.5)
    results=[]
    for rep in range(20):
        fit,ev=split(tr),split(te)
        for i in [0,1]:
            a,b=spread(fit[i]),spread(ev[i])
            cutoff={j:np.median(a[tr['series']==j]) for j in np.unique(tr['series'])}
            q0=np.array([cutoff.get(j,np.nan) for j in te['series']])
            k=int(np.ceil(.90*fit[1-i].shape[1]))-1
            r=mapindex(dict(tr,m=fit[1-i]),te)[0,k]
            limit=np.sort(ev[1-i],axis=1)[:,r]
            fail=100.*(te['ymin']>limit)
            low,high=b<=q0,b>q0
            common=np.intersect1d(te['series'][low],te['series'][high])
            means=[np.mean([fail[mask & (te['series']==j)].mean() for j in common]) for mask in [low,high]]
            results.append([*means,means[0]-means[1],len(common),r+1])
    for name,val in zip(['capacity_narrow','capacity_wide','narrow_minus_wide','mean_series','mean_rank'],np.mean(results,axis=0)):
        record('disjoint',name,val,np.nan,np.nan)
