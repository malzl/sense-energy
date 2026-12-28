"""Fit forecasts of the import limit first, then of ramps. Requires only normalised demand ensembles."""
import argparse, os
import numpy as np
from pathlib import Path
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri
from numba import njit
from itertools import product

TEMPLATES=['history','common','shared','noisy','smoothed','independent']
UPDATES=['identity','one','two','four','eight','shared','noise','partial']
METRICS=('limit','ramp','peak')
KEYS=['proenfo_gfc12','proenfo_gfc14','proenfo_gfc17','ercot_1H','entsoe_1H','neso','europe']
def load(path,t,part):
    f=path/f'{t}_{part}.npz'
    if t=='neso' and not f.exists() and (path/f'{part}.npz').exists(): f=path/f'{part}.npz'
    if f.exists():
        d=dict(np.load(f))
        if 'series' not in d:
            n=len(d['y'])
            d['series']=np.zeros(n,int)
            d['block']=np.arange(n)//2
        d['cluster']=d['series']
    elif t.startswith('portugal'):
        with np.load(path/('original_fit.npz' if part=='train' else t.split('_')[1]+'_test.npz')) as x:
            d=dict(h=x['h'],y=x['y'],block=x['b'],series=x['j'],cluster=x['cluster'])
    else:
        stem=('archive_' if t=='nhs' else 'chronos_')+t+'_'+part
        m=pd.read_csv(path/(stem+'_meta.csv'))
        d=dict(np.load(path/(stem+'_x.npz')))
        d.update(series=m.j.to_numpy(),cluster=m.cluster.to_numpy(),block=m.b.to_numpy())
    assert d['h'].ndim==3 and np.isfinite(d['h']).all() and np.isfinite(d['y']).all()
    return d

def minimum(z):
    x=np.sort(z,axis=-1)[...,::-1]
    b=.4 if x.shape[-1]==168 else .8
    return np.maximum(np.maximum(0.,x[...,0]-.2),((x.cumsum(-1)-b)/np.arange(1,x.shape[-1]+1)).max(-1))

def targets(x):
    return np.stack((minimum(x),np.abs(np.diff(x,axis=-1)).max(-1),x.max(-1)),axis=1)
def rank(x):
    return x.argsort(axis=1,kind='stable').argsort(axis=1)
def templates(x,seed):
    v=np.sort(x,axis=1)
    rng=np.random.default_rng(seed)
    q=ndtri((rank(x)+.5)/x.shape[1])
    effect=rng.normal(size=(*q.shape[:2],1))
    noise=rng.normal(size=q.shape)
    yield x
    yield v
    for z in [q+1.5*effect,q+.5*noise,q+0.5*np.concatenate((q[:,:,:1],q[:,:,:-1]),axis=2)+0.5*np.concatenate((q[:,:,1:],q[:,:,-1:]),axis=2),noise]:
        yield np.take_along_axis(v,rank(z),1)

@njit(cache=True)
def passes(a,threshold,goals):
    # At a given time the eligible rows have nested upper bounds.
    # Assigning in descending order of readings gives a minimum cost matching.
    n,m,t=a.shape
    out=np.empty((n,7,m,t))
    for k in range(n):
        tmp=np.empty(m)
        for u in range(7):
            z=out[k,u]
            z[:]=a[k] if u==0 or u>=4 else out[k,u-1]
            for sweep in range(1 if u>=4 or u==0 else 2**(u-1)):
                for offset in range(2):
                    for i in range(offset,t,2):
                        fixed=a[k,:,i]>=threshold[k]
                        for j in range(m):
                            if u>=4:tmp[j]=goals[k,u-4,j,i]
                            else:tmp[j]=(z[j,i-1] if i>0 else 0.)+(z[j,i+1] if i<t-1 else 0.)
                        order=np.argsort(a[k,:,i])
                        for r in range(m-1,-1,-1):
                            v=a[k,order[r],i]
                            if v>=threshold[k,order[r]]:continue
                            idx=-1
                            for b in range(m):
                                if not fixed[b] and threshold[k,b]>v and (idx==-1 or tmp[b]>tmp[idx]):
                                    idx=b
                            assert idx>=0
                            z[idx,i]=v
                            fixed[idx]=True
    return out

@njit(cache=True)
def gram(data, y):
    # The CRPS of a convex combination is quadratic in its weights.
    n,p,m=data.shape
    q=np.zeros((n,p,p))
    err=np.empty(p)
    for i in range(n):
        for j in range(p):
            err[j]=np.abs(data[i,j]-y[i]).mean()
        for j in range(p):
            for k in range(j+1):
                h=0
                total=0.
                for r,v in enumerate(data[i,j]):
                    while h<m and data[i,k,h]<=v:
                        total+=(2*r-m)*data[i,k,h]
                        h+=1
                    total+=(2*h-m)*v
                while h<m:
                    total+=m*data[i,k,h]
                    h+=1
                q[i,j,k]=q[i,k,j]=.5*(err[j]+err[k]-total/m**2)
    return q
def generate(x,seed):
    parents=list(templates(x,seed))
    raw=np.stack(parents,axis=1)
    n,p,m,t=raw.shape
    a=raw.reshape(-1,m,t)
    g=np.random.default_rng(seed+7).normal(size=(n,m,t))
    e=np.broadcast_to(g[:,None],raw.shape).reshape(a.shape)
    goals=np.stack((np.broadcast_to(a.max(-1,keepdims=True),a.shape),e,a+.5*a.std(axis=1,keepdims=True)*e),axis=1)
    h=minimum(a)
    for lock in [True,False]:
        cap=h if lock else np.full_like(h,np.inf)
        z=passes(a,cap,goals)
        if lock:
            assert np.array_equal(np.maximum(z,h[:,None,:,None]),np.broadcast_to(np.maximum(a,h[:,:,None])[:,None],z.shape))
        for j in range(7):
            assert np.array_equal(np.sort(z[:1,j],axis=1),np.sort(a[:1],axis=1))
        v=np.concatenate((a[:,None],z),axis=1).reshape(n,p*len(UPDATES),m,t)
        s=targets(v)
        if lock:
            for k in [0,2]:
                b=s[:,k].reshape(n,p,len(UPDATES),m)
                np.testing.assert_allclose(b,np.broadcast_to(b[:,:,:1],b.shape),rtol=0.,atol=1.e-9)
                b[:]=b[:,:,:1]
        yield np.sort(s,axis=-1)
def features(d,train):
    vals=[[],[]]
    for i in range(0,len(d['y']),24):
        for j,v in enumerate(generate(d['h'][i:i+24],(413 if train else 1709)+i)):
            vals[j].append(v)
    return np.stack([np.concatenate(v) for v in vals])
def mass(d):
    _,idx,cnt=np.unique(d['series'],return_inverse=True,return_counts=True)
    return 1/(len(cnt)*cnt[idx])
def solve(q,b=None):
    if b is None:
        A=np.ones((1,len(q)));b=np.ones(1)
    else:
        A=np.repeat(np.eye(len(b)),len(q)//len(b),axis=1)
    keep=(b@A)>1.e-10
    q=q[np.ix_(keep,keep)]
    A=A[b>1.e-10][:,keep]
    b=b[b>1.e-10]
    b=b/b.sum()
    initial=(b/A.sum(1))@A
    res=minimize(lambda x:x@q@x,initial,jac=lambda x:2*q@x,method='SLSQP',bounds=[(0.,1.)]*len(initial),
        constraints=[dict(type='eq',fun=lambda x:A@x-b,jac=lambda x:A)],options={'ftol':1.e-12,'maxiter':600})
    if not res.success:raise RuntimeError(res.message)
    w=np.zeros(len(keep));w[keep]=res.x
    return w/w.sum()
def fit(train,arr):
    m=mass(train)
    obs=targets(train['y'])
    matrices=np.array([[np.einsum('n,njk->jk',m,gram(np.ascontiguousarray(v[:,k]),obs[:,k])) for k in [0,1]] for v in arr])
    q=matrices/matrices[0,:,0,0][None,:,None,None]
    idx=np.arange(len(TEMPLATES))*len(UPDATES)
    b=solve(q[0,0][np.ix_(idx,idx)])
    I=np.eye(q.shape[2])
    w={'history':(0,I[0]),'initial':(0,b@I[idx]),'twice':(0,I[2]),'eight':(0,I[4]),
       'constrained':(0,solve(q[0,1],b)),'unrestricted':(1,solve(q[1,1],b)),
       'joint':(1,solve(q[1].mean(axis=0))),'ramp':(1,solve(q[1,1])),
       'joined':(0,solve(q[0].mean(axis=0))),'simple_joint':(0,solve(q[0].mean(axis=0)[np.ix_(idx,idx)])@I[idx]),
       'unfitted':(0,solve(q[0,1],np.eye(len(b))[0]))}
    return w
def crps(x,p,y):
    idx=x.argsort(axis=1)
    x=np.take_along_axis(x,idx,1)
    r=p[idx]
    return np.sum(r*(np.abs(x-y[:,None])-x*(2*r.cumsum(1)-1-r)),axis=1)
def scores(z,w,y):
    res={}
    for k,key in enumerate(METRICS):
        a=z[:,k,w>1e-10].reshape(len(y),-1)
        p=np.repeat(w[w>1e-10],z.shape[-1])
        p=p/p.sum()
        v=y[:,k]
        res[key]=100*crps(a,p,v)
        ix=a.argsort(axis=1)
        sx=np.take_along_axis(a,ix,1)
        cp=p[ix].cumsum(axis=1)
        res[key+'_mean']=100*a@p
        for t in (50,80,90,95):
            q=sx[np.arange(len(y)),(cp<t*.01-1e-12).sum(axis=1)]
            res[key+f'_above{t}']=100.*(v>q)
            res[key+f'_loss{t}']=100.*np.maximum(t*.01*(v-q),(1-t*.01)*(q-v))
    return res
def weighted(d):
    _,sj=np.unique(d['series'],return_inverse=True)
    _,b=np.unique(d['block'],return_inverse=True)
    clusters=pd.factorize(pd.DataFrame(dict(s=sj,g=d['cluster'])).groupby('s').g.first())[0]
    t=np.random.default_rng(413).exponential(size=(3999,b.max()+1))
    w=np.random.default_rng(1324).exponential(size=(3999,clusters.max()+1))[:,clusters]
    ns=sj.max()+1
    n=np.bincount(b*ns+sj,minlength=(b.max()+1)*ns).reshape(-1,ns)
    return (w/w.sum(axis=1,keepdims=True)/(t@n))[:,sj]*t[:,b]
def evaluate(d,data,w,task,dest,external=None):
    y=targets(d['y'])
    v={name:scores(data[i],a,y) for name,(i,a) in w.items()}
    for k in ('limit','peak'):
        np.testing.assert_allclose(v['initial'][k],v['constrained'][k],atol=1.e-7,rtol=0.)
    m=mass(d)
    numeric=pd.DataFrame({key:{k:m@z for k,z in r.items()} for key,r in v.items()}).T
    numeric['n']=len(m)
    numeric['series']=len(np.unique(d['series']))
    numeric.to_csv(dest/(task+'_metrics.csv'),index_label='method')
    print(task, numeric[['limit','ramp','peak','limit_above90','ramp_above90']].round(4).to_string(),flush=True)
    if external is not None:v.update(external)
    keys=('limit','ramp','peak','limit_loss90','ramp_loss90')
    refs=[];delta=[]
    for name in ('constrained','initial','joint'):
        for other in v:
            if other==name:continue
            for key in keys:
                if key not in v[other]:continue
                r=v[name][key]; a=v[other][key]
                dif=r-a
                x=pd.Series(dif).groupby(d['series']).mean()
                refs.append(dict(task=task,method=name,reference=other,metric=key,score=m@r,ref=m@a,diff=m@dif,gain=100*(1-(m@r)/(m@a)),better=(x< -1e-9).sum(),n=len(m)))
                delta.append(dif)
    D=np.column_stack(delta)
    ci=np.quantile(weighted(d)@D,[.025,.975],axis=0)
    pd.DataFrame(refs).assign(low=ci[0],high=ci[1]).to_csv(dest/(task+'_paired.csv'),index=False)
    return v
def run(args,t):
    task=t
    tr,te=[load(args.data,task,part) for part in ('train','test')]
    folder=args.work
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    args.output.mkdir(exist_ok=True,parents=True)
    def calc(part,d):
        f=folder/(task+'_'+part+'_values.npy')
        if not f.exists():
            v=features(d,part=='train')
            np.save(f,v)
        return np.load(f,mmap_mode='r')
    train=calc('train',tr)
    w=fit(tr,train)
    names=[a+'_'+b for a,b in product(TEMPLATES,UPDATES)]
    pd.DataFrame({s:x for s,(_,x) in w.items()},index=names).to_csv(args.output/(task+'_weights.csv'))
    data=calc('test',te)
    v=evaluate(te,data,w,task,args.output)
    np.savez(folder/(task+'_scores.npz'),**{s+'_'+k:r for s,vs in v.items() for k,r in vs.items()})
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('tasks',nargs='+')
    args=a.parse_args()
    for task in args.tasks:run(args,task)
