"""Read-only examination of previously saved forecasts. All output is at panel level.

Set PYTHONPATH to the lift folder in the reproduction package.
The arguments refer to the ARRAY, CONTEXT, PATH and PRIVATE directories
from analyse.sh. PRIVATE contains the archived scoring arrays, not new predictions.
Use an output folder separate from any manuscript.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from argparse import ArgumentParser
from transport import inputs, prepare, mass, weighted, mapindex, quant

def main(args):
    t = args.task
    tr,te = (inputs(args,t,k) for k in ['train','test'])
    for d in (tr,te):
        prepare(d)
        del d['x']
    n=te['m'].shape[1]
    inds=mapindex(tr,te)
    k=int(np.ceil(.90*n))-1
    assert np.all(inds[:,k]==inds[0,k])
    pos=inds[0,k]
    w=mass(te)
    W=weighted(te)
    public = args.output
    archives = args.work
    joint=np.load(archives/(t+'_pathfm_joint.npz'))
    orig=np.load(archives/(t+'_pathfm_lift.npz'))
    wt=np.load(archives/(t+'_pathfm_reweight.npz'))
    q=np.sort(te['m'],axis=1)[:,pos]
    y=te['ymin']
    assert np.max(abs(100*q-orig['local__booked']))<1e-8
    assert np.all(100*(y>q)==joint['joint__limit_above90'])
    assert np.max(abs(np.maximum(90*(y-q),10*(q-y))-joint['joint__limit_loss90']))<1e-8
    R=[]
    def record(model,measure,val,low,high):
        R.append(dict(panel=t,method=model,quantity=measure,estimate=val,low=low,high=high))
    def stats(model,name,v):
        record(model,name,w@v,*np.percentile(W@v,[2.5,97.5]))
    print(t, 'cases',len(y),'native rank',k+1,'revised rank',pos+1,'of',n)
    for m,z in [('PathFM',k),('joint',pos)]:
        record(m,'capacity_rank',z+1,np.nan,np.nan)
        stats(m,'mean_limit',100*np.sort(te['m'],axis=1)[:,z])
    for m in ['PathFM','joint','reweighted']:
        def flag(x):
            if m=='reweighted': a=wt[x+'_above90']
            else:a=joint[('native' if m=='PathFM' else m)+'__'+x+'_above90']
            assert np.isin(a,[0,100]).all()
            return a>0
        cap=flag('limit')
        ramp=flag('ramp')
        for label,s in [('capacity',cap),('ramp',ramp),('both',cap&ramp),('either',cap|ramp)]:
            stats(m,label,100*s)
        stats(m,'ramp_only',100*(ramp&~cap))
        stats(m,'capacity_only',100*(cap&~ramp))
        stats(m,'neither',100*(~cap&~ramp))
        assert np.isclose(w@cap+w@ramp,w@(cap|ramp)+w@(cap&ramp))
    # Compare native upper spread with the median in each individual series
    # during calibration. No test outcomes enter the group assignments.
    def spread(x): return quant(x,.9)-quant(x,.5)
    rel=spread(te['m'])
    prev=spread(tr['m'])
    split={j:np.median(prev[tr['series']==j]) for j in np.unique(tr['series'])}
    threshold=np.array([split.get(i,np.nan) for i in te['series']])
    narrow=rel<=threshold
    wide=rel>threshold
    common=np.intersect1d(te['series'][narrow],te['series'][wide])
    keep=np.isin(te['series'],common)
    # Within each series, give each week the same weight *within the stratum*.
    # Replicates use the same time and cluster multipliers as the full sample.
    mat=np.vstack([w[None,:],W])
    result=np.zeros((len(mat),2,3))
    total=np.zeros(len(mat))
    for j in common:
        jj=te['series']==j
        z=mat[:,jj].sum(1)
        total+=z
        for g,binmask in enumerate([narrow,wide]):
            sub=jj&binmask
            a=mat[:,sub]
            a/=a.sum(1,keepdims=True)
            result[:,g,:]+=z[:,None]*(a@np.array([orig['native__limit_above90'][sub],orig['local__limit_above90'][sub],orig['local__booked'][sub]-orig['native__booked'][sub]]).T)
    result/=total[:,None,None]
    for f,group in enumerate(['narrow','wide','wide_minus_narrow']):
        a = result[:,f] if f<2 else result[:,1]-result[:,0]
        for j,(m,v) in enumerate([('PathFM','capacity'),('joint','capacity'),('joint','increase_in_limit')]):
            record(m,v+'_'+group,a[0,j],*np.percentile(a[1:,j],[2.5,97.5]))
    for k0,x in [('forecast_weeks',len(y)),('series',len(np.unique(te['series']))),('series_both_bins',len(common)),('eligible_narrow',int((keep&narrow).sum())),('eligible_wide',int((keep&wide).sum()))]:
        record('all',k0,x,np.nan,np.nan)
    from support import support
    support(tr,te,w,W,common,narrow,wide,record)
    from simple import compare
    compare(tr,te,w,W,common,threshold,split,record,orig)
    from split_check import split_check
    split_check(tr,te,record)
    f=pd.DataFrame(R)
    print(f[f.method=='joint'].round(3).to_string(index=False),flush=True)
    public.mkdir(exist_ok=True,parents=True)
    f.to_csv(public/(t+'.csv'),index=False)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('task',choices=['sites','brazil','ontario','portugal_original'])
    for k in ['data','work','paths','contexts','output']:
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    args.model='pathfm'
    args.n=112
    main(args)
