"""Fixed two-pass assignment versus fitted weights on the restricted SENSE forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
root=Path(__file__).parent.resolve()
j=root.parents[2]/'experiments'/'icml_discovery'
sys.path.insert(0,str(j/'preserved'))
from budgeted import get_matrix
from repair import cached, configure, mass, solve, network, comparisons
configure()
rows=[]
for task,source in [('sites','chronos'),('trusts','chronos'),('nhs','archive')]:
    train,test=cached(task,source)
    Q,x,_=get_matrix(train,True)
    R,h,_=get_matrix(test,False)
    m=mass(train[0])
    scale=np.einsum("i,ih->h",m,Q[:,:,0,0])
    B=(Q/scale[None,:,None,None])[:,1:].mean(1)
    w=solve(np.einsum("i,ijk->jk",m,B))
    V=np.mean([network(x,h,B,m,s) for s in (413,103,1709)],axis=0)
    fixed=np.einsum("j,ijk,k->i",w,R[:,2],w)
    conditional=np.einsum("ij,ijk,ik->i",V,R[:,2],V)
    data={name:dict(ramp=100*z) for name,z in [('history',R[:,2,0,0]),('direct',R[:,2,4,4]),('joint_fit',fixed),('joint_network',conditional)]}
    t=comparisons(task,test[0],data,14).replace({'ref':{'direct':'twice'},'method':{'direct':'twice'}})
    chk=pd.read_csv(j/'clinical_weekly'/f'{task}_budget_controls.csv').query('sample=="full" and ref=="history"').set_index('method')
    for key in ('joint_fit','joint_network','history'):
        np.testing.assert_allclose(t.query('method==@key and ref=="history"')['mean'].item(),chk.loc[key,'mean'],atol=1.e-7,rtol=0.)
    print(t.query('method=="joint_network" and ref=="twice"').to_string(index=False),flush=True)
    rows.append(t)
pd.concat(rows).to_csv(root/'site_rule.csv',index=False)
