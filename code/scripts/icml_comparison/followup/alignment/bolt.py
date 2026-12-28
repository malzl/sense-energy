"""Do input and output positions explain the preference after fine-tuning?"""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"theory"))
from pilot import SLOTS,TIMES,sample,ROOT

OUT=ROOT/"results/experiments/icml_comparison/followup/alignment/bolt"
MODES=["issue_lead","target_clock","target_lead","issue_clock"]
STEPS=(1,4,16)
BATCH=128

def assign(n,seed):
    assert n%4==0
    z=np.random.default_rng([4326,seed]).random((n//4,4)).argsort(axis=1)
    blocks=np.random.default_rng([2137,seed]).permutation(n//4)%4
    return z.ravel(),np.repeat(blocks,4)

def layout(x,mode):
    # Keep every available observation and mark missing slots explicitly.
    # All rows forecast precisely the 48 values at positions 351 through 398.
    assert x.shape[1]==399 and mode in MODES
    align,output=mode.split('_')
    arr=np.full((len(x),4,351),np.nan,dtype='f')
    for k,t in enumerate(SLOTS):
        left=0 if align=='target' else 15-t
        arr[:,k,left:left+336+t]=x[:,:336+t]
    shifts=15-SLOTS if output=='lead' else np.zeros(4,dtype=int)
    return arr,shifts

def data(args,mode,device="cuda"):
    raw,norm,days=args
    ctx,offset=layout(raw,mode)
    assert np.isfinite(raw).all() and (norm>0).all()
    return tuple(torch.as_tensor(a,device=device,dtype=torch.float32) for a in
        (ctx,raw[:,351:],np.maximum(raw[:,:336].astype(float).std(1),1.e-4),norm,offset))

@torch.inference_mode()
def score(net,ds):
    ctx,y,_,norm,offset=ds
    qweights=torch.tensor([.15]+[.10]*7+[.15],device=ctx.device)
    coeff=2*qweights.cumsum(0)-qweights-1.
    net.eval()
    out=[]
    for k,t in enumerate(offset.tolist()):
        pred=[]
        for a,b in zip(ctx[:,k].split(512),y.split(512),strict=True):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=ctx.device.type=='cuda'):
                q=net(context=a).quantile_preds
            q=q[:,:,int(t):int(t)+48].float().transpose(1,2).sort(-1).values
            pred.append((((q-b[:,:,None]).abs()-q*coeff)*qweights).sum(-1).mean(1))
        out.append(100*torch.cat(pred).double()/norm)
    scores=torch.stack(out,1).cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=-1.e-6
    return scores

def train(net0,tr,te,assigned,fold,seed,h):
    device=tr[0].device
    torch.manual_seed(19723+seed*4+h)
    net=copy.deepcopy(net0)
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-4,fused=True,capturable=device.type=='cuda')
    keep=np.where(fold!=h)[0]
    ctx,y,scale,_,offset=tr
    arr=torch.cat((ctx[keep,assigned[keep]],y[keep],scale[keep,None],offset[assigned[keep],None]),1)
    assert arr.shape==(len(keep),401)
    a=arr[:BATCH].clone()
    use=torch.ones(BATCH,device=device)
    levels=torch.arange(1,10,device=device)[None,None,:]/10
    idx=torch.arange(48,device=device)[None,:]
    def step():
        opt.zero_grad(set_to_none=True)
        slots=idx+a[:,400,None].long()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=ctx.device.type=='cuda'):
            p=net(context=a[:,:351]).quantile_preds
            q=p.transpose(1,2).float().gather(1,slots[:,:,None].expand(-1,-1,9))
            d=a[:,351:399,None]-q
            loss=2*torch.maximum(levels*d,(levels-1)*d).mean((-1,-2))
            obj=(use*loss/a[:,399]).sum()/use.sum()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    out={}
    updates=0
    graph=torch.cuda.CUDAGraph() if device.type=="cuda" else None
    for e in range(1,max(STEPS)+1):
        net.train()
        order=np.random.default_rng([1798,seed,h,e]).permutation(len(keep))
        for batch in arr[order].split(BATCH):
            a[:len(batch)].copy_(batch)
            use[:len(batch)].fill_(1)
            use[len(batch):].fill_(0)
            if graph is None or updates<4:step()
            else:
                if updates==4:
                    with torch.cuda.graph(graph):step()
                graph.replay()
            updates+=1
        if e in STEPS:out[e]=score(net,tr)
    assert updates==max(STEPS)*((len(keep)+BATCH-1)//BATCH)
    assert all(v["step"].item()==updates for v in opt.state.values())
    return out,score(net,te).mean(0)

def run(source,tr,te,net,mode,seed,folder):
    started=time.monotonic()
    assigned,fold=assign(len(tr[0]),seed)
    assert np.all(np.sort(assigned.reshape(-1,4),axis=1)==np.arange(4))
    results=[]
    for h in range(4):
        scores,later=train(net,tr,te,assigned,fold,seed,h)
        for e,sc in scores.items():
            for used in (False,True):
                for i,j in np.ndindex(4,4):
                    keep=((fold!=h)==used)&(assigned==i)
                    results.append(dict(source=source,mode=mode,seed=seed,fold=h,epoch=e,
                        used=used,assigned=TIMES[i],evaluated=TIMES[j],n=keep.sum(),
                        crps=sc[keep,j].mean(),later=later[j] if e==max(STEPS) else np.nan))
        print(source,mode,seed,h,round(time.monotonic()-started,1),later.round(3),flush=True)
    path=folder/f'{source}_{mode}_{seed}.csv'
    pd.DataFrame(results).to_csv(path.with_suffix('.tmp'),index=False)
    path.with_suffix('.tmp').replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    args=parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(6.*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    path=Path('/tmp/sense-icml27-bolt')
    print(hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest(),flush=True)
    model=ChronosBoltModelForForecasting.from_pretrained(str(path),local_files_only=True).cuda().eval()
    assert sum(p.numel() for p in model.parameters())==8652672
    OUT.mkdir(exist_ok=True,parents=True)
    bank={s:sample(s) for s in ('sense','uci')}
    for seed in args.seeds:
        for mode in MODES:
            for src,(tr,te) in bank.items():
                if (OUT/f'{src}_{mode}_{seed}.csv').exists():continue
                run(src,data(tr,mode),data(te,mode),model,mode,seed,OUT)

if __name__=='__main__':main()

