"""Recompute the original and fixed two-pass ramp scores using the Portuguese forecast cache."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
root=Path(__file__).parent.resolve()
j=root.parents[2]/'experiments'/'icml_discovery'
sys.path.insert(0,str(j/'portugal_weekly'))
from weekly import read,method
from budgeted import floor
method.configure()
rows=[]
for cohort in ['original','additional']:
    task='portugal_weekly_'+cohort
    meta, h, y=read(cohort)
    z=[[],[]]
    for i in range(0,len(h),96):
        x=h[i:i+96]
        p=x.max(-1)
        m=floor(x,.4)
        l=p-np.nextafter(p-m,np.inf)
        v=method.step(x,l,0.,2,x)
        np.testing.assert_array_equal(np.sort(v,1),np.sort(x,1))
        np.testing.assert_allclose(np.maximum(x,m[...,None]),np.maximum(v,m[...,None]),atol=1.e-10,rtol=0.)
        obs=method.targets(y[i:i+96])[:,2]
        for k,r in enumerate([x,v]):
            z[k].extend(method.crps(method.targets(r)[:,:,2],obs))
    data={name:dict(ramp=100*np.array(a)) for name,a in zip(['history','twice'],z)}
    t=method.comparisons(task,meta,data,14)
    chk=pd.read_csv(j/'portugal_weekly'/f'{task}_chronos_budget.csv').query('ref=="history" and metric=="ramp"').set_index('method')
    np.testing.assert_allclose(t.query('method=="history"')['mean'].item(),chk.loc['history','mean'],atol=1.e-7,rtol=0.)
    print(t.query('method=="twice"').to_string(index=False),flush=True)
    rows.append(t)
pd.concat(rows).to_csv(root/'portugal_rule.csv',index=False)
