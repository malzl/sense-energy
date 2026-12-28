"""Aggregate comparisons for the main experiments and sensitivity to block length."""
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from transport import weighted,load_data,mass
def comparisons(data,work,output,t):
    d=load_data(data,t,'test')
    group=d['series']
    within=mass(d)
    f=np.load(work/(t+'_pathfm_joint.npz'))
    g=np.load(work/(t+'_pathfm_lift.npz'))
    h=np.load(work/(t+'_controls.npz'))
    if t!='sites':
        regions=[]
        for i,k in enumerate(np.unique(group)):
            ind=group==k
            regions.append(dict(region=i+1,cases=ind.sum(),**{m+'_'+j:g[m+'__'+j][ind].mean() for m in ['native','local'] for j in ['limit','limit_above90','limit_loss90','booked','overrun']}))
        pd.DataFrame(regions).to_csv(output/(t+'_regions.csv'),index=False)
    rows=[]
    for bands in [1,2,4]:
        w=weighted(dict(d,block=d['block']//bands))
        for ref in ['native','affine','climate28','direct_forest','original9','budget9']:
            j=f if ref in ['native','affine'] else h
            for key in ['limit','ramp','peak','limit_above90','ramp_above90','limit_loss90','ramp_loss90']:
                y=f['joint__'+key]
                x=j[ref+'__'+key]
                diff=y-x
                lo,hi=np.percentile(w@diff,[2.5,97.5])
                a,b=np.percentile(w@y,[2.5,97.5])
                wins=sum((diff[group==k]).mean()<-1.e-9 for k in np.unique(group))
                rows.append(dict(weeks=2*bands,ref=ref,measure=key,baseline=within@x,joint=within@y,jointlow=a,jointhigh=b,diff=within@diff,low=lo,high=hi,wins=wins))
    pd.DataFrame(rows).to_csv(output/(t+'_checks.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','work','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('task')
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    comparisons(args.data,args.work,args.output,args.task)
