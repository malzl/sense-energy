"""Compare reweighting a balanced model with changing actual training proportions."""
from early import FOLDER,OUT,TIMES,STEPS,reassign,assign,CONFIGS
import numpy as np
import pandas as pd

def matrix(t,keep,assigned,fold):
    b=t[t.used==keep].copy()
    assert len(b)==4*16
    for h,z in b.groupby('fold'):
        sub=assigned[(fold!=h)==keep]
        sizes=z.groupby('assigned').n.unique()
        for i,k in enumerate(TIMES):
            np.testing.assert_array_equal(sizes[k],[np.sum(sub==i)])
    b['total']=b.n*b.crps
    q=b.groupby(['assigned','evaluated'])[['total','n']].sum()
    return (q.total/q.n).unstack().loc[list(TIMES),list(TIMES)].to_numpy()

def compose():
    cpu=FOLDER.parent/'early_cpu'
    for seed in range(3):
        names=[f'{s}_{m}_{seed}' for s in ['sense','uci'] for m in CONFIGS]
        allcpu=all((cpu/f'{name}_{h}.csv').is_file() for name in names for h in range(4))
        allgpu=all((FOLDER/f'{name}.csv').is_file() for name in names)
        if not (allcpu or allgpu):continue
        for name in names:
            if allgpu:
                tab=pd.read_csv(FOLDER/f'{name}.csv')
            else:
                tab=pd.concat([pd.read_csv(cpu/f'{name}_{h}.csv') for h in range(4)],ignore_index=True)
            assert len(tab)==384 and len(tab.drop_duplicates(['fold','epoch','used','assigned','evaluated']))==384
            assert np.isfinite(tab.crps).all() and tab.crps.min()>=0
            assert (tab.later.notna()==(tab.epoch==16)).all()
            by=tab[tab.epoch==16].groupby(['fold','evaluated']).later.nunique()
            assert (by==1).all()
            yield name,tab,'GPU' if allgpu else 'CPU'

def summarize(complete=True):
    rows=[]
    for name,d,device in compose():
        old=pd.read_csv(OUT/f'{name}.csv')
        print(name,device)
        assert len(d)==len(old)==384
        src,mode,seed=d.loc[0,['source','mode','seed']]
        n=dict(sense=1612,uci=1920)[src]
        a,fold=reassign(n,seed)
        b,ref=assign(n,seed)
        np.testing.assert_array_equal(fold,ref)
        weights=np.bincount(a)/len(a)
        for e in STEPS:
            for t,alloc,fit in [(old,b,'reweighted'),(d,a,'refitted')]:
                part=t[t.epoch==e]
                used=matrix(part,True,alloc,fold)
                withheld=matrix(part,False,alloc,fold)
                avg=part.drop_duplicates(['fold','evaluated']).groupby('evaluated').later.mean().loc[list(TIMES)].to_numpy()
                for kind,values in [('used',weights@used),('withheld',weights@withheld),('later',avg)]:
                    if kind=='later' and e!=16:continue
                    rows.append(dict(source=src,mode=mode,seed=seed,epoch=e,fit=fit,selection=kind,
                        share=weights[0],early=values[0],seventeen=values[1],evening=values[2],midnight=values[3]))
    rates=pd.DataFrame(rows)
    means=rates.drop(columns=['seed']).groupby(['source','mode','epoch','fit','selection']).mean().reset_index()
    def metrics(v):
        v['gain']=100*(1-v.midnight/v.early)
        keys=['source','mode','epoch','fit']+(['seed'] if 'seed' in v else [])
        gains=v.pivot(index=keys,columns='selection',values='gain').reset_index()
        gains['difference']=gains.withheld-gains.used
        return gains
    tmp=metrics(means)
    each=metrics(rates)
    if complete:
        assert len(rates)==12*2*7 and len(tmp)==24
        for tag,z in [('comparisons',tmp),('allocations',each),('scores',means),('fits',rates)]:
            z.to_csv(OUT.parent/f'early_{tag}.csv',index=False)
    print(tmp.query('epoch==16').round(3).to_string(index=False))
    print(each.query("fit=='refitted' and epoch==16").round(3).to_string(index=False))
if __name__=='__main__':summarize()

