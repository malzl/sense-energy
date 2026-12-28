"""Fixed two-pass comparison. Needs the forecast arrays in RUN_CACHE, not meter data in the bundle."""
import sys,os
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).parent.resolve()
j=root.parents[2]/'experiments'/'icml_discovery'
sys.path.insert(0,str(j/'preserved'))
from repair import KEY,laws,grams,targets,comparisons
from budgeted import floor
df=pd.read_csv(root/'panels.csv')
rows=[]
cache=Path(os.environ['RUN_CACHE'])
for row in df.itertuples():
    task=row.task
    h0=np.load(cache/f'chronos_{task}_test_x.npz')
    meta=pd.read_csv(cache/f'chronos_{task}_test_meta.csv')
    weights=pd.read_csv(j/'preserved'/f'{task}_chronos_budget_weights.csv')
    w=weights.loc[weights.method=='joint_fit',list(KEY)].to_numpy().ravel()
    w=w/w.sum()
    terms=[]
    for i in range(0,len(meta),96):
        x=h0['h'][i:i+96]
        y=h0['y'][i:i+96]
        cap=np.nextafter(x.max(-1)-floor(x,.4),np.inf)
        a=np.stack([targets(z) for z in laws(x,cap,1709+i)],axis=1).transpose(0,3,1,2).copy()
        a.sort(axis=-1)
        q=grams(a,targets(y))
        terms.append(np.stack([q[:,:,0,0],q[:,:,4,4],np.einsum('j,nijk,k->ni',w,q,w)],axis=-1))
    arr=100*np.concatenate(terms)
    assert np.allclose(arr[:,0],arr[:,0,:1],atol=1.e-9,rtol=0.)
    results={name:{metric:arr[:,k,i] for k,metric in [(1,'mean'),(2,'ramp')]} for i,name in enumerate(['history','fixed','budget'])}
    t=comparisons(task,meta,results,14).replace({'ref':{'fixed':'twice'}})
    print(type(t),flush=True)
    if isinstance(t,tuple):t=t[0]
    t=pd.DataFrame(t)
    record=t.query('method=="budget" and metric=="ramp" and ref=="history"').iloc[0]
    assert np.isclose(record['mean'],row.budget) and np.isclose(record.ref_mean,row.history)
    c=t.query('method=="budget" and metric=="ramp" and ref=="twice"').iloc[0]
    rows.append(t.query('method=="budget" and ref in ("history","twice")'))
    print(task, c.ref_mean,c['diff'], c.low, c.high,flush=True)
pd.concat(rows).to_csv(root/'two_pass.csv',index=False)
