"""Evaluate the two released TimesFM versions on the sampled GIFT-Eval windows."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from inference import forecast,load
from windows import OUT

BANK=OUT.parent/'gift_windows'
DEST=OUT/'gift'
KEYS=['native','repeat3','repeat2','short']

def get_windows(file):
    with np.load(file) as data:
        raw=data['x']
        y=data['y']
        assert raw.shape==(len(y),512) and 0<len(y)<=64
        assert np.isfinite(y).any(1).all()
        lengths=np.isfinite(raw).sum(1)
        assert np.all(lengths>0)
        np.testing.assert_array_equal(np.isfinite(raw),np.arange(512)>=512-lengths[:,None])
        return [v[-l:] for v,l in zip(raw,lengths,strict=True)],y

@torch.inference_mode()
def run(args):
    task=pd.read_csv(OUT.parent/'gift/public_tasks.csv')
    assert len(task)==97
    DEST.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    for model in args.models:
        base=load('3' if model=='3' else '25',args.device,continuous=model=='continuous')
        for i,k in enumerate(task.task):
            if i%args.shards!=args.shard:continue
            file=BANK/f'{i:03d}.npz'
            if not file.exists():
                if args.partial:continue
                raise FileNotFoundError(file)
            path=DEST/f'{model}_{i:03d}.csv'
            if path.exists():continue
            x,y=get_windows(file)
            if model=='continuous' and 3*y.shape[1]>1024:continue
            tab=pd.DataFrame(dict(task=k,model=model,horizon=y.shape[1],idx=np.arange(len(y)),
                    context=list(map(len,x)),n=np.isfinite(y).sum(1),scale=[float(np.mean(abs(z))) for z in x]))
            for arm in KEYS:
                tab[[arm,arm+'_mae']]=forecast(base,x,y,arm)
            assert np.isfinite(tab[KEYS]).all().all()
            tab.to_csv(path.with_suffix('.tmp'),index=False)
            path.with_suffix('.tmp').replace(path)
            print(model,k,len(y),y.shape[1],round(time.monotonic()-t0,1),flush=True)
        del base
        if args.device=='cuda': torch.cuda.empty_cache()

def stats():
    tab=pd.read_csv(OUT.parent/'gift/public_tasks.csv')[['task','dataset','freq','horizon']]
    ix=pd.read_csv(BANK/'index.csv').sort_values('id').reset_index(drop=True)
    assert ix.task.tolist()==tab.task.tolist() and len(ix)==97
    by={}
    for model in ['25','3','continuous']:
        by[model]=pd.concat([pd.read_csv(x) for x in sorted(DEST.glob(model+'_*.csv'))],ignore_index=True)
        assert np.isfinite(by[model][KEYS]).all().all()
        counts=by[model].groupby('task').size()
        ref=ix if model!='continuous' else ix[ix.horizon*3<=1024]
        np.testing.assert_array_equal(counts.loc[ref.task],ref.n)
        assert len(counts)==len(ref)
    rows=[]
    for model in ['25','continuous']:
        key=['task','horizon','idx','context','scale','n']
        allcases=by[model].merge(by['3'],on=key,suffixes=['_25','_3'],validate='one_to_one')
        assert len(allcases)==len(by[model])
        for task,f in allcases.groupby('task'):
            for metric,extra in [('CRPS',''),('MAE','_mae')]:
                def mean(k,m):
                    return np.average(f[k+extra+'_'+m],weights=f.n)
                for k in KEYS:
                    u,v=mean('native','25'),mean('native','3')
                    a,b=mean(k,'25'),mean(k,'3')
                    assert min(u,v,a,b)>0
                    rows.append(dict(task=task,model=model,metric=metric,arm=k,examples=len(f),values=f.n.sum(),
                        steps=f.horizon.iloc[0],base25=u,base3=v,loss25=a,loss3=b,
                        native=np.log(u/v),relative=np.log(a/b),change=np.log(a/b)-np.log(u/v),
                        flip=(u-v)*(a-b)<0,large=(u-v)*(a-b)<0 and min(abs(np.log(u/v)),abs(np.log(a/b)))>np.log(1.05),
                        worse=(u<a and v<b)))
    out=pd.DataFrame(rows).merge(tab,on='task',validate='many_to_one')
    out.to_csv(OUT/'gift_scores.csv',index=False)
    summary=[]
    for (model,metric,arm),a in out.groupby(['model','metric','arm']):
        for name,f in [('all',a),('<=341',a[a.steps<=341]),('>341',a[a.steps>341]),('64 examples',a[a.examples==64])]:
            if not len(f):continue
            x,g=np.unique(f.dataset,return_inverse=True)
            w=np.random.default_rng(128117).exponential(size=(4999,len(x)))[:,g]
            dif=f.change.to_numpy()
            low,high=100*np.expm1(np.percentile((w@dif)/w.sum(1),[2.5,97.5]))
            summary.append(dict(model=model,metric=metric,arm=arm,scope=name,tasks=len(f),datasets=len(x),
                examples=f.examples.sum(),values=f['values'].sum(),flips=f.flip.sum(),large=f.large.sum(),
                both_worse=(f.flip&f.worse).sum(),advantage=100*(1-np.exp(f.relative.mean())),
                change=100*np.expm1(dif.mean()),low=low,high=high))
    summary=pd.DataFrame(summary)
    summary.to_csv(OUT/'gift_summary.csv',index=False)
    print(summary.query('metric=="CRPS"').round(3).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',choices=['3','25','continuous'],nargs='+',default=['25','3','continuous'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--summarize',action='store_true')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    args=p.parse_args()
    if args.summarize:stats()
    else:run(args)

