"""Known access to target dates in the earlier controlled continued-training study."""
import numpy as np
import pandas as pd
from windows import BASE,OUT

def panel(src):
    root=BASE/'overlap'
    with np.load(root/f'{src}.npz') as data, np.load(root/f'units_{src}_frozen.npz') as frozen:
        ids=frozen['ids']
        ix=data['j'][ids]
        groups=data['g']
        fold=data['fold'][ix]
        base=frozen['values'][:2,0].T
        assert np.array_equal(np.unique(ix),np.arange(len(groups)))
    # First column is CRPS on 90-minute means, second repeats each mean three times.
    fits={}
    for period in (0,1):
        for f in (0,1):
            values=[]
            for seed in (103,239,379):
                with np.load(root/f'units_{src}_tiny_{seed}_{f}_{period}.npz') as z:
                    np.testing.assert_array_equal(ids,z['ids'])
                    values.append(z['values'][:2,0].T)
            fits[period,f]=np.stack(values)
    d={}
    check=pd.read_csv(root/f'units_{src}.csv').query("metric=='crps' and kind=='gain_repeated'").set_index('arm')
    for t,(own,other) in enumerate([('prefix','disjoint'),('full','contemporary')]):
        for match,label in enumerate((own,other)):
            z=np.where((fold==match)[None,:,None],fits[t,0],fits[t,1])
            d[label]=np.stack([z[:,ix==j].astype(float).mean(1) for j in range(len(groups))])
            coarse,repeat=d[label].mean((0,1))
            np.testing.assert_allclose(100*(1-repeat/coarse),check.loc[label,'estimate'],rtol=1e-6)
    d['frozen']=np.repeat(np.array([base[ix==j].astype(float).mean(0) for j in range(len(groups))])[:,None,:],3,axis=1)
    return d,groups

def measure(scores,label):
    coarse,repeat=scores.T
    assert np.min(scores)>0
    if label=='accuracy at training interval':return -np.log(repeat)
    if label=='accuracy at coarse interval':return -np.log(coarse)
    assert label=='response'
    # Here repetition restores the training interval, reversing the expected sign relative to fev.
    return np.log(coarse/repeat)

def evaluate(src):
    d,groups=panel(src)
    uniq,idx=np.unique(groups,return_inverse=True)
    wt=np.random.default_rng(4331).exponential(size=(4999,len(uniq)))[:,idx]
    wt/=wt.sum(1,keepdims=True)
    out=[]
    for label in ('response','accuracy at training interval','accuracy at coarse interval'):
        u={k:measure(v.mean(1),label) for k,v in d.items()}
        for aa,bb in [('full','prefix'),('contemporary','disjoint'),('full','disjoint'),('disjoint','frozen'),('prefix','disjoint'),('interaction','')]:
            if aa=='interaction':
                r=u['full']-u['prefix']
                l=u['contemporary']-u['disjoint']
            else:
                r,l=u[aa],u[bb]
            delta=r-l
            w=(delta>0)+0.5*(delta==0)
            # Cross-series discrimination is descriptive. Versions use identical sites and targets.
            auc=(r[:,None]>l[None,:])+.5*(r[:,None]==l[None,:])
            lo,hi=np.percentile(100*(wt@delta),[2.5,97.5])
            wl,wh=np.percentile(wt@w,[2.5,97.5])
            out.append(dict(panel=src,score=label,first=aa,second=bb,n=len(groups),groups=len(uniq),
                log_points=100*delta.mean(),lo=lo,hi=hi,wins=w.sum(),fraction=w.mean(),fl=wl,fh=wh,auc=auc.mean()))
    return out

if __name__=='__main__':
    a=pd.DataFrame(evaluate('sense')+evaluate('uci'))
    print(a.query("score=='response' or (first=='full' and second=='prefix')").round(3).to_string(index=False))
    a.to_csv(OUT/'controlled.csv',index=False)

