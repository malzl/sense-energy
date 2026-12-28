"""Generate aggregate CDFs for the ERCOT panel from the research cache, on CPU."""
from pathlib import Path
import numpy as np
import os,sys
import pandas as pd
root=Path(__file__).parent.resolve()
cache=Path(os.environ['RUN_CACHE'])
project=root.parents[2]/'experiments/icml_discovery'
sys.path.insert(0,str(project/'ramp_bounds'))
from check import bounds
sys.path.insert(0,str(project/'preserved'))
from repair import step
from budgeted import floor
data=np.load(cache/'chronos_ercot_1H_test_x.npz')
scalar=np.load(cache/'ercot_1H_scalar_cdf.npz')
h,y=data['h'],data['y']
assert h.shape==(160,28,168)
f=floor(h,.4)
cap=h.max(-1)-np.nextafter(h.max(-1)-f,np.inf)
z=step(h,cap,0.,2,h)
def ramp(x):return np.abs(np.diff(x,axis=-1)).max(-1)
rr=np.arange(0.,.201,.0005)
raw,rev=ramp(h),ramp(z)
c=np.array([bounds(x.T.copy(),m,rr)[:,2] for x,m in zip(h,f)])
a=(rev[:,:,None]<=rr).mean(1)
b=((scalar['x'][:,:,None]<=rr)*scalar['p'][:,:,None]).sum(1)
assert (c>=a-1.e-10).all()
d=pd.DataFrame(dict(percent=100*rr,original=(raw[:,:,None]<=rr).mean((0,1)),revised=a.mean(0),upper=c.mean(0),scalar=b.mean(0),observed=(ramp(y)[:,None]<=rr).mean(0)))
d.to_csv(root/'ercot_curve.csv',index=False)
print(d.iloc[(d.scalar-d.upper).argmax()])
print(d.iloc[110:230:15])
# Select the smaller of the two middle discrepancies among the 160 forecasts.

gaps=np.array([max(((s<=s[:,None])*p).sum(1)-bounds(x.T.copy(),m,s)[:,2]) for x,m,s,p in zip(h,f,scalar['x'],scalar['p'])])
k=gaps.argsort(kind='stable')[79]
assert (gaps>1.e-7).sum()==122 and (gaps>=.05).sum()==93
# Locate each jump of the bound by bisection. The matching size is integral.
lo=np.zeros(28)
hi=lo+max(raw[k])
for _ in range(38):
    m=(lo+hi)/2
    reaches=bounds(h[k].T.copy(),f[k],m)[:,2] >= np.arange(1,29)/28
    hi[reaches]=m[reaches]
    lo[~reaches]=m[~reaches]
t=np.unique(np.r_[0.,.21,hi,scalar["x"][k],raw[k],rev[k]])
cur=pd.DataFrame(dict(percent=t*100,original=(raw[k]<=t[:,None]).mean(1),revised=(rev[k]<=t[:,None]).mean(1),upper=bounds(h[k].T.copy(),f[k],t)[:,2],scalar=((scalar['x'][k]<=t[:,None])*scalar['p'][k]).sum(1)))
cur.to_csv(root/'ercot_example.csv',index=False)
print(k,gaps[k],cur.iloc[(cur.scalar-cur.upper).argmax()])
