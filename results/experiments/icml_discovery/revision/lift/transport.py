"""Recalibrate capacity without changing ramps or scheduled peak reductions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PUBLIC=['proenfo_gfc12','proenfo_gfc14','proenfo_gfc17','ercot_1H','entsoe_1H','neso','europe']
def load_data(path,t,part):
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

def minimum(z,c=.2,b=.4):
    # Signed residual target used internally. No battery may charge.
    x=np.sort(z,axis=-1)[...,::-1]
    return np.maximum(x[...,0]-c,((x.cumsum(-1)-b)/np.arange(1,x.shape[-1]+1)).max(-1))
def ramp(z):
    return np.abs(np.diff(z,axis=-1)).max(-1)

def mass(d):
    _,idx,cnt=np.unique(d['series'],return_inverse=True,return_counts=True)
    return 1/(len(cnt)*cnt[idx])

def weighted(d):
    _,sj=np.unique(d['series'],return_inverse=True)
    _,b=np.unique(d['block'],return_inverse=True)
    clusters=pd.factorize(pd.DataFrame(dict(s=sj,g=d['cluster'])).groupby('s').g.first())[0]
    t=np.random.default_rng(413).exponential(size=(3999,b.max()+1))
    w=np.random.default_rng(1324).exponential(size=(3999,clusters.max()+1))[:,clusters]
    ns=sj.max()+1
    n=np.bincount(b*ns+sj,minlength=(b.max()+1)*ns).reshape(-1,ns)
    return (w/w.sum(axis=1,keepdims=True)/(t@n))[:,sj]*t[:,b]
def inputs(args,t,part):
    d=load_data(args.data,t,part)
    key='portugal_original' if t.startswith('portugal') and part=='train' else t
    if args.model=='chronos':d['x']=d['h']
    else:
        stem=key+'_'+part
        f=args.paths/(stem+'_pathfm.npy')
        ctx=(args.contexts or args.paths)/(stem+'_contexts.npz')
        with np.load(ctx) as h:norm=h['context'].mean(1)
        z=np.load(f,mmap_mode='r')
        assert len(z)==len(d['y'])==len(norm)
        d['x']=np.maximum(z[:,:args.n].astype(float)/norm[:,None,None],0.)
    assert np.isfinite(d['x']).all()
    return d
def crps(x,y):
    # Last dimension = equally likely atoms
    n=x.shape[-1]
    return 100*(np.abs(x-y[...,None]).mean(-1)-np.sort(x,axis=-1)@((2*np.arange(n)+1-n)/n**2))
def mapindex(tr,te,key='pit',shrink=0.):
    """Learn a monotone CDF recalibration from completed training forecasts only."""
    a=np.sort(tr['m'],axis=1)
    n=a.shape[1];m=mass(tr)
    t=tr['ymin']
    z=(np.arange(n)+.5)/n
    if key=='pit':
        rank=((a<t[:,None]).sum(1)+.5*(a==t[:,None]).sum(1)+.5)/(n+1)
        prob=m@(rank[:,None]<=np.arange(1,n)[None,:]/n)
    elif key=='isotonic':
        from scipy.optimize import isotonic_regression
        denom=m@np.diff(a,axis=1)
        num=m@np.maximum(0.,a[:,1:]-np.maximum(a[:,:-1],t[:,None]))
        prob=isotonic_regression((num+1.e-12*np.arange(1,n)/n)/(denom+1.e-12),weights=denom+1.e-12).x
    else: raise ValueError(key)
    prob=(1-shrink)*prob+shrink*np.arange(1,n)/n
    return np.tile(np.searchsorted(prob,z),(len(te['ymin']),1))
def quant(x,p):
    return np.quantile(x,p,axis=-1,method='inverted_cdf')
def summary(x,y,key):
    s={key:crps(x,y),key+'_bias':100*(x.mean(-1)-y)}
    for t in (50,80,90,95):
        u=y-quant(x,t/100)
        s[key+f'_above{t}']=100.*(u>0)
        s[key+f'_loss{t}']=np.maximum(t*u,(t-100)*u)
    return s
def prepare(d):
    d['m']=np.maximum(minimum(d['x']),0.)
    d['ymin']=np.maximum(minimum(d['y']),0.)
def ranks(m,index):
    order=np.argsort(m,axis=1,kind='stable')
    inv=np.argsort(order,axis=1)
    idx=np.take_along_axis(order,np.take_along_axis(index,inv,axis=1),axis=1)
    return idx,np.take_along_axis(m,idx,axis=1)
def marginal_screen(tr,te):
    m=te['m'];r=ramp(te['x']);y=te['ymin'];obs=ramp(te['y'])
    base=mass(te)
    out={}
    for name in ['raw','pit','half','isotonic','resid','affine']:
        if name=='raw': q=m
        elif name in ['pit','half','isotonic']:
            idx,q=ranks(m,mapindex(tr,te,'isotonic' if name=='isotonic' else 'pit',.5 if name=='half' else 0.))
        else:
            ct=tr['m'].mean(1)
            st=np.maximum(tr['m'].std(1),.01)
            errs=(tr['ymin']-ct)/st
            target=m.mean(1)
            scale=np.maximum(m.std(1),.01)
            if name=='resid':
                q=target[:,None]+scale[:,None]*np.quantile(errs,(np.arange(m.shape[1])+.5)/m.shape[1])
            else:q=target[:,None]+(scale[:,None]*errs.mean()+(m-target[:,None])*errs.std())
        s=summary(q,y,'limit')
        if name in ['raw','pit','half','isotonic']:
            s.update(summary(r if name=='raw' else np.take_along_axis(r,idx,axis=1),obs,'ramp'))
        out[name]={k:base@v for k,v in s.items()}
    return pd.DataFrame(out).T
def cli():
    p=argparse.ArgumentParser()
    for k in ['data','contexts','paths','work','output']:
        p.add_argument('--'+k,type=Path,required=k in ['data','output'])
    p.add_argument('--model',choices=['pathfm','chronos'],default='pathfm')
    p.add_argument('--n',type=int,default=112)
    p.add_argument('--screen',action='store_true')
    p.add_argument('tasks',nargs='+')
    return p.parse_args()
if __name__=='__main__':
    args=cli()
    args.output.mkdir(parents=True,exist_ok=True)
    for task in args.tasks:
        tr,te=[inputs(args,task,k) for k in ('train','test')]
        prepare(tr); prepare(te)
        if args.screen:
            a=marginal_screen(tr,te)
            print(task,a[['limit','limit_above90','limit_loss90','ramp','ramp_above90']].round(3).to_string(),flush=True)
            a.to_csv(args.output/(task+'_screen.csv'))
        else:
            from experiment import run
            run(args,task,tr,te)
