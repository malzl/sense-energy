"""Average size of ramps under historical ranks, two smoothing passes and fixed weights."""
import numpy as np
from pathlib import Path
import pandas as pd
import sys,os
root=Path(__file__).parent.resolve()
j=root.parents[2]/'experiments'/'icml_discovery'
sys.path.insert(0,str(j/'preserved'))
from repair import KEY,laws,configure,mass,crps
from budgeted import floor
configure()
rows=[]
cache=Path(os.environ['RUN_CACHE'])
def ramp(z):return np.max(np.abs(np.diff(z,axis=-1)),axis=-1)
for task in ['sites','nhs','trusts']+pd.read_csv(root/'panels.csv').task.tolist()+['portugal_weekly_original','portugal_weekly_additional']:
    source='archive' if task=='nhs' else 'chronos'
    sub='clinical_weekly' if task in ('sites','trusts') else 'preserved'
    if task.startswith('portugal'):
        sub='portugal_weekly'
        a=np.load(Path(os.environ['PT_FORECASTS'])/(task.split('_')[-1]+'_test.npz'))
        meta=pd.DataFrame({'j':a['j']})
    else:
        a=np.load(cache/f'{source}_{task}_test_x.npz')
        meta=pd.read_csv(cache/f'{source}_{task}_test_meta.csv')
    weights=pd.read_csv(j/sub/f'{task}_{source}_budget_weights.csv')
    w=weights.loc[weights.method=='joint_fit',list(KEY)].to_numpy().ravel()
    w=w/w.sum()
    h=a['h']
    y=a['y']
    m=mass(meta)
    base=ramp(h)
    obs=ramp(y)
    scores=[]
    means=[]
    for i in range(0,len(h),96):
        x=h[i:i+96]
        p=x.max(-1)
        cap=np.nextafter(p-floor(x,.4 if task!='nhs' else .8),np.inf)
        z=np.stack([ramp(v) for v in laws(x,cap,1709+i)],axis=1)
        assert np.array_equal(z[:,0],base[i:i+96])
        scores.extend(crps(z[:,4],obs[i:i+96]))
        means.extend(z.mean(-1))
    e=np.array(means)
    assert np.isclose(100*m@crps(base,obs),pd.read_csv(j/sub/f'{task}_{source}_budget.csv').query('method=="history" and ref=="history" and metric=="ramp"')['mean'].item(),atol=1.e-7,rtol=0.)
    r=dict(task=task,n=len(m),observed=100*m@obs,historical=100*m@base.mean(-1),twice=100*m@e[:,4],fixed=100*m@(e@w),twice_crps=100*m@np.array(scores))
    rows.append(r);print(r,flush=True)
    pd.DataFrame(rows).to_csv(root/'ramp_means.csv',index=False)
