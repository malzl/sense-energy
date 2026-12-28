"""Cross-model check on genuine univariate benchmark windows."""
import argparse, os, tarfile, time
import numpy as np
import pandas as pd
import torch
from uni2ts.model.moirai2 import Moirai2Module, Moirai2Forecast
from windows import HUB, OUT, BASE, specs, candidates
from inference import forecast

def predictor(device):
    path=HUB/'models--Salesforce--moirai-2.0-R-small/snapshots/30f43ff08c8494f4943ae1521e9d4e94a0fbb389'
    net=Moirai2Module.from_pretrained(str(path),local_files_only=True).to(device).eval()
    np.testing.assert_allclose(net.quantile_levels,np.arange(1,10)/10)
    print(sum(p.numel() for p in net.parameters()),flush=True)
    def run(x,h):
        c=max(map(len,x))
        assert (h+15)//16 + (c+15)//16<=512
        f=Moirai2Forecast(prediction_length=h,context_length=c,module=net,target_dim=1,
                           feat_dynamic_real_dim=0,past_feat_dynamic_real_dim=0).eval().to(device)
        batch=np.zeros((len(x),c),dtype='f')
        for i,v in enumerate(x):
            batch[i,-len(v):]=v
        p=torch.as_tensor(batch[:,:,None],device=device)
        pad=torch.arange(c,device=device)[None,:]<(c-torch.tensor(list(map(len,x)),device=device))[:,None]
        pred=[]
        step=16 if h>64 else 64
        for i in range(0,len(p),step):
            s=slice(i,i+step)
            q=f(p[s],~pad[s,:,None],pad[s])
            pred.append(q.transpose(1,2).cpu().numpy())
        return np.sort(np.concatenate(pred),axis=-1)
    return run

@torch.inference_mode()
def run(args):
    started=time.time()
    if args.device=='cuda':
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and torch.cuda.device_count()==1
        torch.set_float32_matmul_precision('high')
    else: assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    predict=predictor(args.device)
    dest=OUT/f'fev_moirai_{args.count}'
    dest.mkdir(exist_ok=True,parents=True)
    data=specs()
    with tarfile.open(BASE/'observed/fev-6bd7352.tar.gz') as t:
        ref=pd.read_csv(t.extractfile('benchmarks/fev_bench/results/moirai-2_0.csv')).set_index('task_name')
    assert ref.trained_on_this_dataset.sum()==28
    data=data.sort_values('horizon',ascending=args.device=='cpu')
    for task in data.itertuples():
        if task.Index%args.shards!=args.shard: continue
        output=dest/f'{task.Index:03d}.csv'
        if output.exists():continue
        s,c=candidates(task,n=args.count)
        r=ref.loc[task.task_name]
        assert s and c==task.num_forecasts==r.num_forecasts and r.horizon==task.horizon and r.target==task.target
        x=[v[0] for v in s]
        y=np.stack([v[1] for v in s])
        tab=pd.DataFrame(dict(task=task.task_name,family=task.family,moirai_flag=r.trained_on_this_dataset,
                 row=[v[2] for v in s],column=[v[3] for v in s],window=[v[4] for v in s],
                 start=[v[6] for v in s],context=list(map(len,x)),horizon=task.horizon,
                 mean_abs=[v[5] for v in s],n=np.isfinite(y).sum(1)))
        for key in ['native','repeat3','short','repeat2']:
            tab[[key,key+'_mae']]=forecast(predict,x,y,key)
        temp=output.with_suffix('.partial'+args.device)
        tab.to_csv(temp,index=False)
        if not output.exists(): temp.replace(output)
        print(task.Index,task.task_name,len(y),task.horizon,round(time.time()-started,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--count',type=int,default=64)
    run(p.parse_args())

