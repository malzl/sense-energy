"""Change the actual training proportions while holding folds and batches fixed."""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from bolt import OUT, TIMES, STEPS, assign, data, sample, train

FOLDER=OUT.parent/'early'
CONFIGS=('issue_lead','target_clock')

def reassign(n,seed):
    assigned,fold=assign(n,seed)
    blocks=fold[::4]
    # Preserve the original four-way allocations in 40% of blocks, stratified by fold.
    rng=np.random.default_rng([2195,seed])
    for h in range(4):
        pos=rng.permutation(np.flatnonzero(blocks==h))
        assigned.reshape(-1,4)[pos[:round(.6*len(pos))],:]=0
    assert np.max(abs(np.bincount(assigned)/len(assigned)-[.7,.1,.1,.1]))<.005
    return assigned,fold

def fit(source,tr,te,net,mode,seed):
    started=time.monotonic()
    assigned,fold=reassign(len(tr[0]),seed)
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
    path=FOLDER/f'{source}_{mode}_{seed}.csv'
    pd.DataFrame(results).to_csv(path.with_suffix('.tmp'),index=False)
    path.with_suffix('.tmp').replace(path)

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-balanced", action="store_true",
                        help="Also fit complete CPU repetitions with the precision of the balanced GPU models.")
    args = parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(6.*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    path=Path('/tmp/sense-icml27-bolt')
    model=ChronosBoltModelForForecasting.from_pretrained(str(path),local_files_only=True).cuda().eval()
    assert sum(p.numel() for p in model.parameters())==8652672
    FOLDER.mkdir(exist_ok=True,parents=True)
    bank={s:sample(s) for s in ('sense','uci')}
    for seed in range(3):
        if not args.match_balanced and all((OUT.parent/'early_cpu'/f'{src}_{m}_{seed}_{h}.csv').is_file()
               for src in bank for m in CONFIGS for h in range(4)):
            print('Complete CPU repetition',seed,flush=True)
            continue
        for mode in CONFIGS:
            for src,(tr,te) in bank.items():
                if (FOLDER/f'{src}_{mode}_{seed}.csv').exists():continue
                fit(src,data(tr,mode),data(te,mode),model,mode,seed)

if __name__=='__main__':main()

