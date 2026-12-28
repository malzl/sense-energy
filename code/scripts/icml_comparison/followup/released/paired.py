"""Compare responses to unchanged inputs one year apart within the same series."""
import argparse
from datetime import timedelta
import sys
import time
import numpy as np
import pandas as pd
import torch
from windows import BASE, ROOT, OUT
from inference import load, forecast

POST=pd.Timestamp("2025-10-03")
PRE=pd.Timestamp('2024-10-04')
assert (POST-PRE).days == 364
STOP=pd.Timestamp("2026-09-05 21:00")

def paired(name,interval=14):
    if name=='NESO':
        y=pd.read_csv(ROOT/'code/data/external/neso/generation_mix_halfhourly.csv',usecols=['DATETIME','WIND'],
                      parse_dates=['DATETIME']).sort_values('DATETIME').set_index('DATETIME').loc[PRE:STOP,'WIND']
        assert y.index.equals(pd.date_range(PRE,STOP,freq='30min')) and np.isfinite(y).all()
        x=y.to_numpy('f')[None,:]
        scale=np.ones(1)
        group=np.zeros(1,int)
        active=np.ones((len(y)+47)//48,bool)
        interval=2
    else:
        with np.load(BASE/'overlap/sense.npz') as data:
            dates=pd.date_range(end='2026-05-08',periods=len(data['active']))
            np.testing.assert_array_equal(dates.dayofyear,data['doy'])
            t=dates.get_loc(PRE)
            x=data['x'][:,t*48:]
            group=data['g']
            active=data['active'][t:]
            # one fixed normalisation determined before either evaluation
            scale=np.nanmean(data['x'][:,:t*48].astype(float),axis=1)
            assert np.isfinite(scale).all() and (scale>0).all()
            assert interval in (2,14)
    shift=364*48
    idx=np.arange(768+47,x.shape[1]-shift-95,interval*48)
    matrix=idx[:,None]+np.arange(-768,96)
    valid=active[matrix//48].all(1)&active[(matrix+shift)//48].all(1)
    complete=valid[None,:]&np.isfinite(x[:,matrix]).all(2)&np.isfinite(x[:,matrix+shift]).all(2)
    site,w=np.where(complete)
    days=idx[w]//48
    assert (idx[w].max()+95)*timedelta(minutes=30)+PRE.to_pydatetime()<pd.Timestamp("2025-09-15")
    a,b=[x[site[:,None],matrix[w]+offset] for offset in (0,shift)]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return np.concatenate([a,b]).astype('f'),group[site],days,scale[site],site

def contrast(scores):
    before=100*(1-scores[...,1]/scores[...,0])
    after=100*(1-scores[...,3]/scores[...,2])
    return np.stack([before,after,after-before],axis=-1)

def summarize(name,scores,g,day,site,metric):
    total=scores.sum(axis=0)
    out={}
    for days in (14,28):
        _,gn=np.unique(g,return_inverse=True)
        block=(day-day.min())//days
        t=np.zeros((gn.max()+1,block.max()+1,8))
        np.add.at(t,(gn,block),scores.reshape(len(g),8))
        rng=np.random.default_rng(864)
        a,b=[rng.exponential(size=(4999,n)) for n in t.shape[:2]]
        avg=np.einsum('ij,ik,jkl->il',a,b,t,optimize=True).reshape(-1,2,4)
        vals=contrast(avg)
        estimates=contrast(total)
        for label,sample,point in zip(('2.5','3','2.5 minus 3'),
                [vals[:,0],vals[:,1],vals[:,0]-vals[:,1]],
                [estimates[0],estimates[1],estimates[0]-estimates[1]],strict=True):
            for j,term in enumerate(('before','after','after minus before')):
                row=out.setdefault((label,term),dict(panel=name,metric=metric,version=label,period=term,
                      pairs=len(g),series=len(np.unique(site)),groups=len(np.unique(g)),origins=len(np.unique(day)),estimate=point[j]))
                row[f'lo{days}'],row[f'hi{days}']=np.percentile(sample[:,j],[2.5,97.5])
    return list(out.values())

@torch.inference_mode()
def run(args):
    started=time.time()
    data={name:paired(name,args.interval) for name in (['SENSE'] if args.interval==2 else ['NESO','SENSE'])}
    for name,(z,g,d,scale,site) in data.items():
        print(name,len(g),len(np.unique(g)),len(np.unique(d)),len(np.unique(site)),flush=True)
    if args.check:return
    output=[]
    preds={}
    for version in ('25','3'):
        model=load(version,args.device)
        for name,(z,g,d,scale,site) in data.items():
            results=[]
            for key in ('native','repeat3'):
                loss=np.concatenate([forecast(model,a[:,:768],a[:,768:],key) for a in np.array_split(z,(len(z)+63)//64)])
                results.append(loss.reshape(2,len(g),2))
                print(name,version,key,round(time.time()-started,2),flush=True)
            preds[name,version]=np.stack(results,axis=1).reshape(4,len(g),2).transpose(1,0,2)
        del model
    for name,(z,g,d,scale,site) in data.items():
        for k,metric in enumerate(('CRPS','MAE')):
            scores=np.stack([preds[name,v][:,:,k] for v in ('25','3')],axis=1)
            output+=summarize(name,scores/scale[:,None,None],g,d,site,metric)
            if name=='SENSE':
                output+=summarize('SENSE kWh',scores,g,d,site,metric)
                # Same contribution per site and scale from the historical period.
                weights=1/np.bincount(site)[site]
                output+=summarize('SENSE equal site',scores*(weights/scale)[:,None,None],g,d,site,metric)
        if name=='NESO':
            table=pd.read_csv(ROOT/'results/papers/icml_forecast_audit/replication/tables/released_control.csv')
            for v,version in enumerate(('timesfm-2.5','timesfm-3')):
                ref=table.query("panel=='NESO' and metric=='CRPS' and model==@version").iloc[0]
                z=preds[name,('25','3')[v]][:,2:,0].mean(axis=0)
                print(version,z,ref.native,ref.repeated)
                if not np.allclose(z,[ref.native,ref.repeated],rtol=.01): print("CHECK CPU reproduction")
        pd.DataFrame(output).to_csv(OUT/('before_after.csv' if args.interval==14 else 'before_after_all.csv'),index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--interval',type=int,choices=[2,14],default=14)
    run(p.parse_args())

