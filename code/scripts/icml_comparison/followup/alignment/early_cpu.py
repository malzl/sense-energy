"""Change the actual training proportions while holding folds and batches fixed."""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from bolt import OUT, TIMES, STEPS, assign, data, sample, train

FOLDER=OUT.parent/'early_cpu'
CONFIGS=('issue_lead','target_clock')

from early import reassign

def fit(source,tr,te,net,mode,seed,h):
    started=time.monotonic()
    assigned,fold=reassign(len(tr[0]),seed)
    results=[]
    for h in (h,):
        scores,later=train(net,tr,te,assigned,fold,seed,h)
        for e,sc in scores.items():
            for used in (False,True):
                for i,j in np.ndindex(4,4):
                    keep=((fold!=h)==used)&(assigned==i)
                    results.append(dict(source=source,mode=mode,seed=seed,fold=h,epoch=e,
                        used=used,assigned=TIMES[i],evaluated=TIMES[j],n=keep.sum(),
                        crps=sc[keep,j].mean(),later=later[j] if e==max(STEPS) else np.nan))
        print(source,mode,seed,h,round(time.monotonic()-started,1),later.round(3),flush=True)
    path=FOLDER/f'{source}_{mode}_{seed}_{h}.csv'
    pd.DataFrame(results).to_csv(path.with_suffix('.tmp'),index=False)
    path.with_suffix('.tmp').replace(path)

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    args=parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    path=Path('/tmp/sense-icml27-bolt')
    model=ChronosBoltModelForForecasting.from_pretrained(str(path),local_files_only=True).cpu().eval()
    assert sum(p.numel() for p in model.parameters())==8652672
    FOLDER.mkdir(exist_ok=True,parents=True)
    bank={}
    for seed in args.seeds:
        for i,(h,m,s) in enumerate(np.ndindex(4,2,2)):
            if i%args.workers!=args.worker:continue
            src=('sense','uci')[s]
            mode=CONFIGS[m]
            if (FOLDER/f'{src}_{mode}_{seed}_{h}.csv').exists():continue
            if (OUT.parent/'early'/f'{src}_{mode}_{seed}.csv').exists():continue
            if src not in bank:bank[src]=sample(src)
            tr,te=bank[src]
            print(src,mode,seed,h,'started',flush=True)
            fit(src,data(tr,mode,'cpu'),data(te,mode,'cpu'),model,mode,seed,h)
if __name__=='__main__':main()

