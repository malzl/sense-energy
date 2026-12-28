"""Exploratory joint correction of capacity and largest ramp after the fixed comparison."""
from transport import (mapindex,inputs,prepare,ranks,cli,ramp,minimum,mass,weighted,crps,summary)
import numpy as np
from numba import njit
import pandas as pd

@njit(cache=True)
def bounds(lo,hi,a):
    n=len(lo)
    for i in range(1,n):
        lo[i]=max(lo[i],lo[i-1]-a)
        hi[i]=min(hi[i],hi[i-1]+a)
    for i in range(n-2,-1,-1):
        lo[i]=max(lo[i],lo[i+1]-a)
        hi[i]=min(hi[i],hi[i+1]+a)

@njit(cache=True)
def solve(x,m,q,target):
    # Return trajectory, achieved ramp, optimal radius. Hold zero capacities fixed.
    d=np.maximum(0.,x-m)
    t=len(x)
    low=np.max(np.abs(np.diff(d)))
    if m<=0.:return x.copy(),low,0.
    high=low
    for i in range(t-1):
        if d[i]==0. or d[i+1]==0.:
            high=max(high,q+max(d[i],d[i+1]))
    a=max(low,min(high,target))
    p=np.where(d>0.,q+d,0.)
    h=q+d
    s=x.copy()
    v=x.copy()
    bounds(p,h,a)
    bounds(s,v,a)
    base=max(0.,np.max(p-v),np.max(s-h),.5*np.max(s-v))
    r=np.inf
    high_i=-1
    low_j=-1
    best=-np.inf
    eps=1.e-11*max(1.,x.max(),q)
    for i in range(t):
        for j in (i-1,i+1):
            if j<0 or j>=t or h[i]-p[j]<a-eps: continue
            trial=max(base,a+p[j]-v[i],a+s[j]-h[i],.5*(a+s[j]-v[i]))
            if trial<r-eps or (trial<=r+eps and x[i]-x[j]>best):
                r=trial
                high_i=i
                low_j=j
                best=x[i]-x[j]
    assert high_i>=0
    i,j=high_i,low_j
    l=np.maximum(p,s-r)
    u=np.minimum(h,v+r)
    zj=max(l[j],min(.5*(x[i]+x[j]-a),u[i]-a))
    l[j]=u[j]=zj
    l[i]=u[i]=zj+a
    bounds(l,u,a)
    y=np.maximum(0.,np.minimum(u,np.maximum(l,.5*(s+v))))
    return y,a,r

@njit(cache=True)
def reconstruct(x,m,q,a):
    z=x.copy()
    b=a.copy()
    r=a.copy()
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            z[i,j],b[i,j],r[i,j]=solve(x[i,j],m[i,j],q[i,j],a[i,j])
    return z,b,r

def recalibrate(tr,te,key):
    if key=='ramp':
        train=dict(tr,m=ramp(tr['x']),ymin=ramp(tr['y']))
        values=ramp(te['x'])
    else:train=tr;values=te['m']
    return ranks(values,mapindex(train,te))[1]

def joint_batch(x,y,m,q,a):
    q=np.where(m<=0.,0.,q)
    d=np.maximum(0.,x-m[:,:,None])
    z,b,r=reconstruct(x,m,q,a)
    assert np.max(np.abs(np.abs(z-x).max(2)-r))<1e-8
    assert np.max(np.abs(ramp(z)-b))<1e-8
    assert np.max(np.abs(np.maximum(0.,z-q[:,:,None])-d))<1e-8
    assert np.max(np.abs(np.maximum(0.,minimum(z))-q))<1e-8
    r0=ramp(x)
    sc=x*(b/np.maximum(r0,1e-14))[:,:,None]
    alt=np.maximum(0.,sc+(q-minimum(sc))[:,:,None])
    result={}
    for k,path in [('native',x),('affine',alt),('joint',z)]:
        cap=np.maximum(0.,minimum(path))
        ra=ramp(path)
        v=summary(ra,ramp(y),'ramp')
        v.update(summary(cap,np.maximum(0.,minimum(y)),'limit'))
        v.update(summary(path.max(2),y.max(1),'peak'))
        v['hour']=crps(path.transpose(0,2,1),y).mean(1)
        v['mean']=crps(path.mean(2),y.mean(1))
        v['radius']=100*np.abs(path-x).max(2).mean(1)
        v['distance']=100*np.abs(path-x).mean((1,2))
        v['edited']=100*(np.abs(path-x)>1e-8).mean((1,2))
        v['infeasible']=100*(np.abs(ra-a)>1e-8).mean(1)
        v['different_d']=100*(np.abs(np.maximum(0.,path-cap[:,:,None])-d).max(2)>1e-8).mean(1)
        v['separate']=crps(a,ramp(y))
        v['gap']=100*np.abs(ra-a).mean(1)
        result[k]=v
    return result

def run(args,t):
    tr,te=[inputs(args,t,k) for k in ('train','test')]
    prepare(tr);prepare(te)
    q=recalibrate(tr,te,'limit')
    a=recalibrate(tr,te,'ramp')
    out={}
    for i in range(0,len(q),96):
        s=slice(i,i+96)
        z=joint_batch(te['x'][s],te['y'][s],te['m'][s],q[s],a[s])
        for k,v in z.items():
            for j,val in v.items():out.setdefault(k,{}).setdefault(j,[]).append(val)
    res={k:{j:np.concatenate(v) for j,v in d.items()} for k,d in out.items()}
    w=mass(te)
    interval=weighted(te)
    path=args.output/t
    summary_table=pd.DataFrame([dict(method=k,**{j:w@c for j,c in v.items()}) for k,v in res.items()])
    print(t,summary_table[['method','limit','ramp','ramp_above90','ramp_loss90','hour','distance','radius','infeasible','different_d']].round(4).to_string(index=False),flush=True)
    summary_table.to_csv(str(path)+'_scores.csv',index=False)
    pairs=[]
    for ref in ['native','affine']:
        keys=sorted(res[ref])
        v=np.column_stack([res['joint'][j]-res[ref][j] for j in keys])
        lo,hi=np.percentile(interval@v,[2.5,97.5],axis=0)
        pairs.extend(dict(reference=ref,measure=j,mean=g,low=l,high=h) for j,g,l,h in zip(keys,w@v,lo,hi))
    pd.DataFrame(pairs).to_csv(str(path)+'_paired.csv',index=False)
    if args.work:
        np.savez_compressed(args.work/(t+'_'+args.model+'_joint.npz'),**{k+'__'+j:v for k,d in res.items() for j,v in d.items()})
if __name__=='__main__':
    args=cli()
    args.output.mkdir(parents=True,exist_ok=True)
    for t in args.tasks:run(args,t)
