"""Paired inference, deterministic task sampling and decile-based CRPS."""
import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
from windows import HUB, OUT, specs, candidates

def load(version, device, continuous=True):
    if device=='cuda':
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and torch.cuda.device_count()==1
        torch.set_float32_matmul_precision('high')
    else:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if version=='25':
        import timesfm
        path=HUB/'models--google--timesfm-2.5-200m-pytorch/snapshots/1d952420fba87f3c6dee4f240de0f1a0fbc790e3'
        model=timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(path),torch_compile=False,local_files_only=True)
        def run(x,h):
            model.compile(timesfm.ForecastConfig(
                max_context=max(map(len,x)),max_horizon=h,per_core_batch_size=min(len(x),64),
                normalize_inputs=True,use_continuous_quantile_head=continuous,fix_quantile_crossing=True))
            return model.forecast(horizon=h, inputs=list(x))[1][:,:,1:]
    else:
        import timesfm3
        path=HUB/'models--google--timesfm-3.0-pytorch/snapshots/297aa8f81ab7e152fa70c00de64e2da596d50572'
        model=timesfm3.TimesFM3Forecaster.from_pretrained(str(path),device=device,
                   local_files_only=True,per_core_batch_size=64)
        np.testing.assert_allclose(model.config.quantiles,np.arange(1,10)/10)
        def run(x,h):
            pred=model.predict_batch(contexts=list(x),horizon=h,return_quantiles=True)
            return np.stack([r.quantiles for r in pred])
    return run

def scores(q,y):
    # Probability .15 for endpoint deciles, .10 otherwise, as in the paired wind analysis.
    assert q.shape==(*y.shape,9) and np.isfinite(q).all()
    q=q.astype(float)
    p=np.array([.15]+[.1]*7+[.15])
    coeff=p*(2*p.cumsum()-p-1)
    cr=(np.abs(q-y[:,:,None])@p - np.sort(q,axis=2)@coeff)
    ae=np.abs(q[:,:,4]-y)
    valid=np.isfinite(y)
    return np.stack([np.where(valid,x,0.).sum(axis=1)/valid.sum(axis=1) for x in [cr,ae]],axis=1)

def forecast(run,x,y,key):
    factor=int(key[-1]) if key.startswith("repeat") else 1
    z=[np.repeat(row, factor) if key!='short' else row[-max(1,len(row)//4):] for row in x]
    h=y.shape[1]
    q=run(z,h*factor)
    q=q.astype(float).reshape(len(y),h,factor,9).mean(2)
    return scores(q,y)

@torch.inference_mode()
def run(args):
    started=time.time()
    predict=load(args.version,args.device)
    dest=OUT/f'fev_{args.version}_{args.count}'
    dest.mkdir(exist_ok=True,parents=True)
    data=specs()
    if args.device=='cuda':
        data=data.loc[sorted(data.index,key=lambda i:abs(i-55))]
    if args.reverse:
        data=data.iloc[::-1]
    for task in data.itertuples():
        if task.Index%args.shards!=args.shard:continue
        output=dest/f'{task.Index:03d}.csv'
        if output.exists():continue
        s,c=candidates(task,n=args.count)
        assert s and c==task.num_forecasts
        x=[v[0] for v in s]
        y=np.stack([v[1] for v in s])
        tab=pd.DataFrame(dict(task=task.task_name,version=args.version,family=task.family,flag=task.flag,
                 row=[v[2] for v in s],column=[v[3] for v in s],window=[v[4] for v in s],
                 start=[v[6] for v in s],context=list(map(len,x)),horizon=task.horizon,
                 mean_abs=[v[5] for v in s],n=np.isfinite(y).sum(1)))
        for key in ['native','repeat3','short','repeat2']:
            tab[[key,key+'_mae']]=forecast(predict,x,y,key)
        temp=output.with_suffix('.gputmp' if args.device=='cuda' else ('.revtmp' if args.reverse else '.partial'))
        tab.to_csv(temp,index=False)
        try:
            os.link(temp,output)
        except FileExistsError:
            # A forward scan finished the same task during the final batch.
            old=pd.read_csv(output)
            for name in ['row','window','task']:
                np.testing.assert_array_equal(old[name],tab[name])
            for name in ['native','short','repeat2','repeat3']:
                print('duplicate task, mean CRPS',task.Index,name,old[name].mean(),tab[name].mean(),flush=True)
                np.testing.assert_allclose(old[name].mean(),tab[name].mean(),rtol=.005,atol=1e-6)
        finally:
            temp.unlink()
        print(task.Index,task.task_name,len(y),round(time.time()-started,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--version',choices=['25','3'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--reverse',action='store_true')
    run(p.parse_args())

