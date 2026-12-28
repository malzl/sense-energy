"""Paired representation experiments with versioned local benchmark data."""
import ast
from pathlib import Path
import tarfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / 'results/experiments/icml_comparison'
OUT = BASE / 'followup/released'
HUB = Path.home()/'.cache/huggingface/hub'
FEV = HUB/'datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc'
SPECS = {'_'.join(f.parent.relative_to(FEV).parts): f.parent for f in FEV.rglob('*.parquet')}

def specs():
    with tarfile.open(BASE/'observed/fev-6bd7352.tar.gz') as t:
        data = pd.read_csv(t.extractfile('benchmarks/fev_bench/results/timesfm-2_5.csv'))
        v3 = pd.read_csv(t.extractfile('benchmarks/fev_bench/results/timesfm-3.csv'))
    assert len(data)==100 and not v3.trained_on_this_dataset.any()
    family = pd.read_csv(ROOT/'results/papers/icml_forecast_audit/replication/tables/released_benchmark.csv')
    data=data.merge(family[['task_name','family','flag']],on='task_name',validate='1:1')
    assert all(data.flag==data.trained_on_this_dataset)
    return data

def candidates(task, n=64, context=512):
    """Sample sorted by row/target/window, no outcome-based selection of dates."""
    path=SPECS[task.dataset_config]
    cols=ast.literal_eval(task.target) if task.target.startswith('[') else [task.target]
    tab=pq.read_table(path,columns=['timestamp',*cols],use_threads=False)
    clock=tab.column('timestamp').combine_chunks()
    lengths=np.diff(clock.offsets.to_numpy())
    wins=[]
    for w in range(task.num_windows):
        if task.initial_cutoff.startswith('-'):
            end=lengths+int(task.initial_cutoff)+w*task.window_step_size
        else:
            offset=pd.DateOffset(days=(7 if task.task_name.endswith('1W') else 1)*w*task.window_step_size)
            date=(pd.Timestamp(task.initial_cutoff)+offset).to_datetime64()
            end=np.array([np.searchsorted(s.values.to_numpy(),date,side='right') for s in clock])
        for row in np.where((end>=task.min_context_length)&(end+task.horizon<=lengths))[0]:
            wins.extend((row,k,w,end[row]) for k in cols)
    rng=np.random.default_rng([83109,int(task.Index)])
    chosen=rng.permutation(len(wins))
    samples=[]
    for i in chosen:
        row,col,w,end=wins[i]
        z=tab.column(col)[row].values
        start=max(0,end-context)
        v=z.slice(start,end+task.horizon-start).to_numpy(zero_copy_only=False).astype('f')
        x,y=v[:-task.horizon],v[-task.horizon:]
        assert len(y)==task.horizon and len(x)==end-start
        if not (np.isfinite(x).any() and np.isfinite(y).any()): continue
        x=np.where(np.isfinite(x),x,np.nan)
        x=pd.Series(x).ffill().fillna(0.).to_numpy()
        if len(x)<2:continue
        samples.append((x,y,row,col,w,float(np.mean(np.abs(x))),str(clock[row].values[end].as_py())))
        if len(samples)==n: break
    return samples,len(wins)

if __name__=='__main__':
    meta=[]
    for task in specs().itertuples():
        s,c=candidates(task)
        assert s
        meta.append(dict(task=task.task_name,n=len(s),candidates=c,expected=task.num_forecasts,context=max(len(v[0]) for v in s),
                         target_start=min(v[-1] for v in s),target_last=max(v[-1] for v in s)))
    a=pd.DataFrame(meta)
    print(a[a.candidates!=a.expected].to_string(index=False),a.n.sum())
    print(a.target_last.max())
    a.to_csv(OUT/'cases.csv',index=False)

