"""Empirical lower bound on failure for a limit selected inside the path sample."""
import numpy as np
def support(tr,te,w,W,common,narrow,wide,record):
    for d,stage in [(tr,'prior'),(te,'test')]:
        diff=d['ymin']-d['m'].max(axis=1)
        if stage=='prior':
            from transport import mass
            record('support','failure_floor_prior',mass(d)@(100.*(diff>0)),np.nan,np.nan)
        else:
            for name,r in [('floor',100.*(diff>0)),('overrun_floor',100*np.maximum(diff,0.))]:
                record('support',name,w@r,*np.percentile(W@r,[2.5,97.5]))
                for g,label in [(narrow,'narrow'),(wide,'wide')]:
                    vals,weights=[],[]
                    for s in common:
                        sj=te['series']==s
                        ww=np.vstack([w[None,sj&g],W[:,sj&g]])
                        vals.append((ww@r[sj&g])/ww.sum(1))
                        weights.append(np.r_[w[sj].sum(),W[:,sj].sum(1)])
                    z=np.asarray(weights)
                    f=(z*np.asarray(vals)).sum(0)/z.sum(0)
                    record('support',name+'_'+label,f[0],*np.percentile(f[1:],[2.5,97.5]))
