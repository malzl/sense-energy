"""Capacity forecasts and matched trajectory corrections. All intervals are one hour."""
import numpy as np
from numba import njit
import pandas as pd
from transport import (ramp,minimum,mass,summary,weighted,crps,quant,mapindex,ranks)

@njit(cache=True)
def project(x,ms,q0):
    b,n,t=x.shape
    out=x.copy()
    q=ms.copy()
    floors=np.zeros(n)
    a=np.empty(n)
    lo=np.empty(t)
    hi=np.empty(t)
    moved=np.zeros(b)
    for h in range(b):
        order=np.argsort(ms[h])
        targets=np.sort(q0[h])
        assigned=ms[h]<=0
        zeros=assigned.sum()
        for i in range(n):
            z=x[h,i]
            j=np.argmax(np.abs(np.diff(z)))
            a[i]=abs(z[j]-z[j+1])
            floors[i]=max(0.,ms[h,i]-min(z[j],z[j+1]))
            if q0[h,i]<floors[i] or (assigned[i] and q0[h,i]>0): moved[h]+=1/n
        threshold=np.sort(floors)
        for k in range(zeros,n):
            goal=max(targets[k],threshold[k])
            i=0
            for i in order:
                if not assigned[i] and floors[i]<=goal: break
            assert not assigned[i] and floors[i]<=goal
            assigned[i]=True
            q[h,i]=goal
            z=x[h,i]
            j=np.argmax(np.abs(np.diff(z)))
            shift=goal-ms[h,i]
            for l in range(t):
                if z[l]>=ms[h,i] or l==j or l==j+1:
                    lo[l]=max(0.,z[l]+shift)
                    hi[l]=lo[l]
                else:
                    lo[l]=0.
                    hi[l]=goal
                if l>0:
                    lo[l]=max(lo[l],lo[l-1]-a[i])
                    hi[l]=min(hi[l],hi[l-1]+a[i])
            for l in range(t-1,-1,-1):
                if l<t-1:
                    lo[l]=max(lo[l],lo[l+1]-a[i])
                    hi[l]=min(hi[l],hi[l+1]+a[i])
                out[h,i,l]=min(hi[l],max(lo[l],z[l]))
    return out,q,moved

def scaled(x,q):
    top=np.sort(x,axis=2)[:,:,::-1]
    h=np.minimum((q+.2)/np.maximum(top[:,:,0],1e-14),
                 ((q[:,:,None]*np.arange(1,x.shape[-1]+1)+.4)/np.maximum(1e-14,top.cumsum(-1))).min(-1))
    return np.where((q==0.)[:,:,None],x,x*h[:,:,None])

def sequential(y,limit):
    left=np.full(len(y),.4)
    peak=np.zeros(len(y))
    for z in y.T:
        u=np.minimum(left,np.clip(z-limit,0.,.2))
        left-=u
        peak=np.maximum(peak,z-u)
    return peak

def scores(x,y,z,m):
    r=ramp(z)
    mz=np.maximum(0.,minimum(z))
    s=summary(mz,np.maximum(0.,minimum(y)),'limit')
    s.update(summary(r,ramp(y),'ramp'))
    s.update(summary(z.max(2),y.max(1),'peak'))
    s['hour']=crps(z.transpose(0,2,1),y).mean(1)
    s['mean']=crps(z.mean(2),y.mean(1))
    s['distance']=100*np.abs(z-x).mean((1,2))
    s['edited']=100*(np.abs(z-x)>1e-9).mean((1,2))
    s['gain_changed']=100*(np.abs(np.maximum(0.,z-mz[:,:,None])-np.maximum(0.,x-m[:,:,None])).max(2)>1e-8).mean(1)
    s['ramp_changed']=100*(np.abs(r-ramp(x))>1.e-8).mean(1)
    lim=quant(mz,.9)
    s['booked']=100*lim
    realized=sequential(y,lim)
    s['overrun']=100*np.maximum(0.,realized-lim)
    assert np.all(((realized>lim)==(s['limit_above90']>0)) | (np.abs(realized-lim)<1e-9))
    return s,mz

def batch(x,y,m,idx,q0):
    local,q,moved=project(x,m,q0)
    assert np.allclose(local.min(),max(local.min(),0.))
    assert np.max(np.abs(ramp(x)-ramp(local)))<1.e-8
    shifts=(q-m)[:,:,None]
    yield_from={}
    for k in ['native','resample','uniform','scale','peak_only','local']:
        if k=='native':z=x
        if k=='resample':z=np.take_along_axis(x,idx[:,:,None],axis=1)
        if k=='uniform':z=np.maximum(0.,x+shifts)
        if k=='scale':z=scaled(x,q)
        if k=='peak_only':z=np.where(x>=m[:,:,None],x+shifts,np.minimum(x,q[:,:,None]))
        if k=='local':z=local
        s,mt=scores(x,y,z,m)
        if k not in ['native','resample']: assert np.max(np.abs(mt-q))<1e-8
        if k in ['local','uniform','peak_only']: assert np.max(s['gain_changed'])==0.
        if k=='local':
            assert np.max(s['ramp_changed'])==0.
            s['reassign']=100*moved
            s['infeasible']=100*(np.abs(np.sort(q,axis=1)-np.sort(q0,axis=1))>1.e-8).mean(1)
        if k in ['native','local']:
            for frac in [.25,.5,.75]:
                s['battery'+str(int(frac*100))]=crps(np.maximum(0.,minimum(z,.2*frac,.4*frac)),np.maximum(0.,minimum(y,.2*frac,.4*frac)))
        yield_from[k]=s
    return yield_from

def report(te,res,path):
    w=mass(te)
    interval=weighted(te)
    rows=[]
    for k,v in res.items():
        rows.append(dict(method=k,**{j:w@c for j,c in v.items()}))
    table=pd.DataFrame(rows)
    table.to_csv(str(path)+'_scores.csv',index=False)
    print(path,table[['method','limit','limit_above90','limit_loss90','ramp','hour','distance','infeasible']].round(4).to_string(index=False),flush=True)
    contrasts=[]
    for ref,other in [('native','local'),('resample','local'),('scale','local'),('peak_only','local'),('uniform','local'),('native','resample'),('native','native')]:
        cols=list(set(res[ref])&set(res[other]))
        cols.sort()
        vals=np.column_stack([res[other][k]-(res[ref][k] if ref!=other else 0.) for k in cols])
        a=w@vals
        lo,hi=np.percentile(interval@vals,[2.5,97.5],axis=0)
        contrasts.extend(dict(method=other,reference=ref if ref!=other else 'zero',measure=k,mean=u,low=l,high=h) for k,u,l,h in zip(cols,a,lo,hi))
    pd.DataFrame(contrasts).to_csv(str(path)+'_paired.csv',index=False)

def run(args,t,tr,te):
    idx,q0=ranks(te['m'],mapindex(tr,te))
    out={}
    for i in range(0,len(idx),96):
        s=slice(i,i+96)
        z=batch(te['x'][s],te['y'][s],te['m'][s],idx[s],q0[s])
        for k,v in z.items():
            for j,val in v.items():out.setdefault(k,{}).setdefault(j,[]).append(val)
    res={k:{j:np.concatenate(v) for j,v in d.items()} for k,d in out.items()}
    path=args.output/t
    if args.work:
        args.work.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(args.work/(t+'_'+args.model+'_lift.npz'),**{k+'__'+j:v for k,d in res.items() for j,v in d.items()})
    report(te,res,path)
