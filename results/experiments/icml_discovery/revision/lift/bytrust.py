"""Sensitivity to excluding a trust from calibration, holding the forecasts fixed."""
from joint import *
from transport import mapindex

def leaveout(tr,te):
    q=np.zeros_like(te['m'])
    a=q.copy()
    ar=ramp(te['x'])
    train={'m':ramp(tr['x']),'ymin':ramp(tr['y']),'series':tr['series']}
    for g in np.unique(te['cluster']):
        left=tr['cluster']!=g
        test=te['cluster']==g
        for data,values,out in [(tr,te['m'],q),(train,ar,a)]:
            j=mapindex({k:data[k][left] for k in ['m','series','ymin']},{'ymin':te['ymin'][test]})
            out[test]=ranks(values[test],j)[1]
    return q,a
if __name__=='__main__':
    args=cli()
    tr,te=[inputs(args,'sites',k) for k in ('train','test')]
    prepare(tr);prepare(te)
    q,a=leaveout(tr,te)
    out={}
    for i in range(0,len(q),96):
        s=slice(i,i+96)
        z=joint_batch(te['x'][s],te['y'][s],te['m'][s],q[s],a[s])
        for k,v in z.items():
            for j,val in v.items():out.setdefault(k,{}).setdefault(j,[]).append(val)
    res={k:{j:np.concatenate(v) for j,v in d.items()} for k,d in out.items()}
    w=mass(te)
    interval=weighted(te)
    rows=[]
    for ref in ['native','affine']:
        keys=sorted(res[ref])
        v=np.column_stack([res['joint'][j]-res[ref][j] for j in keys])
        lo,hi=np.percentile(interval@v,[2.5,97.5],axis=0)
        rows.extend(dict(reference=ref,measure=j,baseline=w@res[ref][j],joint=w@res['joint'][j],diff=g,low=l,high=h) for j,g,l,h in zip(keys,w@v,lo,hi))
    pd.DataFrame(rows).to_csv(args.output/'bytrust.csv',index=False)
