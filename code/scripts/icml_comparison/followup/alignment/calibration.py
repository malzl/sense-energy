"""Frozen decoder states and forecasts. Site-level quantities remain in memory."""
from pathlib import Path
import sys
import os
import numpy as np
import pandas as pd
import torch
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'theory'))
import pilot
from pilot import SLOTS,TIMES
from scipy.linalg import cho_factor,cho_solve

OUT=Path(__file__).resolve().parents[5]/'results/experiments/icml_comparison/followup/alignment'
P=np.array([.15]+[.10]*7+[.15])
COEF=P*(2*P.cumsum()-P-1)

@torch.inference_mode()
def extract(net,data):
    x,scale,_=data
    feats,offs=[],[]
    # Preserve the complete sequence available by 16:30, then extend to each issue.
    for t in SLOTS:
        blocks=[]
        qs=[]
        def capture(_,args):
            blocks.append(args[0].detach().cpu().numpy().reshape(len(args[0]),-1))
        hook=net.output_patch_embedding.register_forward_pre_hook(capture)
        for block in torch.tensor(x[:,:336+t],dtype=torch.float32).split(128):
            q=net(context=block).quantile_preds
            qs.append(q[:,:,15-t:63-t].numpy().transpose(0,2,1))
        hook.remove()
        z=np.concatenate(blocks).astype('d')
        assert z.shape==(len(x),256)
        feats.append(z/np.linalg.norm(z,axis=1,keepdims=True).clip(min=1e-8))
        offs.append(np.concatenate(qs))
    hist=x[:,:336].astype('d')
    sd=hist.std(1).clip(min=1e-4)
    q=np.stack(offs,1)
    errors=(q-x[:,None,351:,None].astype('d'))/sd[:,None,None,None]
    return np.stack(feats,1),errors,100*sd/scale

def loss(e,scale):
    ordered=np.sort(e,axis=-1)
    return ((abs(ordered)@P-ordered@COEF).mean(-1)*scale[:,None])

def assess(data,a,index,test,reg=1.,check=False):
    x,e,scale=data
    rows=np.arange(len(a))
    sel=x[rows,a]
    resid=-e[rows,a,:,4]
    # The decoder forecasts never change, only which residuals share regression parameters.
    gap=15-SLOTS if index=='lead' else np.zeros(4,dtype=int)
    edges=np.unique(np.r_[gap,gap+48])
    fit=np.full(e.shape[:3],np.nan)
    omit=fit.copy()
    if test is not None:
        xt,et,st=test
        later=np.full(et.shape[:3],np.nan)
    for lo,hi in zip(edges,edges[1:]):
        sub=rows[(lo>=gap[a])&(hi<=gap[a]+48)]
        d=sel[sub]
        target=resid[sub[:,None],np.arange(lo,hi)[None,:]-gap[a[sub],None]]
        def linear(f,t):
            chol=cho_factor(f.T@f+reg*np.eye(f.shape[1]))
            return cho_solve(chol,f.T@t),cho_solve(chol,f.T).T
        w,inf=linear(d,target)
        lev=(inf*d).sum(1)
        assert lev.max()<1
        diff=(d@w-target)/(1-lev[:,None])
        for k in np.flatnonzero((lo>=gap)&(hi<=gap+48)):
            ix=slice(lo-gap[k],hi-gap[k])
            fit[:,k,ix]=x[:,k]@w
            omit[:,k,ix]=fit[:,k,ix]
            omit[sub,k,ix]+=diff*(x[sub,k]*inf).sum(1)[:,None]
            if check:
                keep=np.arange(len(sub))!=5
                ref=linear(d[keep],target[keep])[0]
                np.testing.assert_allclose(x[sub[5],k]@ref,omit[sub[5],k,ix],atol=1.e-9)
            if test is not None: later[:,k,ix]=xt[:,k]@w
    assert np.isfinite(omit).all() and np.isfinite(fit).all()
    if test is not None: assert np.isfinite(later).all()
    return (loss(e+fit[:,:,:,None],scale),loss(e+omit[:,:,:,None],scale),
           loss(et+later[:,:,:,None],st) if test is not None else None)

def main():
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    net=ChronosBoltModelForForecasting.from_pretrained('/tmp/sense-icml27-bolt',local_files_only=True).eval()
    assert sum(p.numel() for p in net.parameters())==8652672
    start=time.time()
    tables=[]
    results=[]
    for src in ('sense','uci'):
        train,test=pilot.sample(src)
        # Uniform sample without replacement, shared by all methods; saves computation.
        pick=np.random.default_rng(20261219).permutation(len(test[0]))[:2048]
        test=tuple(v[pick] for v in test)
        tr,te=extract(net,train),extract(net,test)
        print(src,'forecasts',time.time()-start,flush=True)
        for seed in range(12):
            rng=np.random.default_rng([4326,seed])
            signs=rng.random((len(train[0])//4,4)).argsort(axis=1)
            for mix in ('balanced','early'):
                a=signs.copy()
                if mix=='early': a[rng.permutation(len(a))[:round(.6*len(a))]]=0
                a=a.ravel()
                for reg in (1.,.1,10.) if seed<4 else (1.,):
                    for mode in ('lead','target'):
                        r,o,f=assess(tr,a,mode,te if seed<4 else None,reg,check=(seed==0))
                        benefit=o-r
                        for i,j in np.ndindex(4,4):
                            tables.append(dict(data=src,mix=mix,alignment=mode,seed=seed,reg=reg,assigned=TIMES[i],
                                evaluated=TIMES[j],gain=benefit[a==i,j].mean()))
                        for k in range(4):
                            results.append(dict(data=src,mix=mix,alignment=mode,seed=seed,reg=reg,evaluated=TIMES[k],
                                reused=r[:,k].mean(),omitted=o[:,k].mean(),
                                later=f[:,k].mean() if f is not None else np.nan,
                                original=loss(te[1][:,k:k+1],te[2]).mean() if f is not None else np.nan))
        print(src,'fitted',time.time()-start,flush=True)
        pd.DataFrame(tables).to_csv(OUT/'cells.csv',index=False)
        pd.DataFrame(results).to_csv(OUT/'scores.csv',index=False)
if __name__=='__main__':main()

