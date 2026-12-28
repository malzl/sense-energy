"""Exploratory comparisons on forecast arrays. No future observations enter the rules."""
import numpy as np
from transport import mapindex,mass,quant,crps

def compare(tr,te,w,W,common,threshold,split,record,orig):
    n=tr['m'].shape[1]
    k=int(np.ceil(.9*n))-1
    def narrow(d):
        med=np.array([split.get(j,np.inf) for j in d['series']])
        return (quant(d['m'],.9)-quant(d['m'],.5))<=med
    g,gg=narrow(tr),narrow(te)
    # A missing earlier median defaults to the unstratified forecast.
    stratified=np.tile(mapindex(tr,tr)[0],(2,1))
    for j in [0,1]:
        subset={k:tr[k][g==j] for k in ['m','series','ymin']}
        stratified[j]=mapindex(subset,subset)[0]
    for i,desc in enumerate(['wide','narrow']):
        record('two_ranks',desc+'_rank',stratified[i,k]+1,np.nan,np.nan)
    def forecasts(d,group):
        x=np.sort(d['m'],axis=1)
        idx=mapindex(tr,d)
        bins=stratified[group.astype(int)]
        if d is te: bins[~np.isfinite(threshold)]=idx[~np.isfinite(threshold)]
        return dict(static=np.take_along_axis(x,idx,axis=1),
                    two_ranks=np.take_along_axis(x,bins,axis=1))
    fit,test=forecasts(tr,g),forecasts(te,gg)
    # A simple additive correction to the original 90th percentile.
    # Weighted order statistic gives each earlier series equal mass.
    a=mass(tr)
    residual=tr['ymin']-quant(tr['m'],.90)
    ix=residual.argsort()
    b=residual[ix[np.searchsorted(a[ix].cumsum(),.9)]]
    qcal={j:x[:,k] for j,x in fit.items()}
    qtest={j:x[:,k] for j,x in test.items()}
    for d,qq in [(tr,qcal),(te,qtest)]:
        qq['additive']=np.maximum(0,quant(d['m'],.9)+b)
    for name in ['two_ranks','additive']:
        off=a@(qcal['static']-qcal[name])
        qtest[name+'_matched']=np.maximum(0,qtest[name]+off)
        assert np.min(qcal[name]+off)>=0
        assert np.isclose(a@(qcal[name]+off),a@qcal['static'])
    def outcomes(q):
        e=te['ymin']-q
        # The controller discharges whenever needed to stay below q.
        left=np.full(len(q),.4)
        peak=np.zeros(len(q))
        for z in te['y'].T:
            u=np.minimum(left,np.clip(z-q,0.,.2))
            left-=u
            peak=np.maximum(peak,z-u)
        assert np.all(((peak>q)==(e>0)) | (np.abs(peak-q)<1.e-9))
        return dict(limit=100*q,fail=100.*(e>0),loss=np.maximum(90*e,-10*e),
                    overrun=100*np.maximum(peak-q,0),shortfall=100*np.maximum(e,0))
    def report(name,key,v):
        record(name,key,w@v,*np.percentile(W@v,[2.5,97.5]))
    cmp=outcomes(qtest['static'])
    assert np.max(abs(cmp['overrun']-orig['local__overrun'])) < 1.e-8
    for name,q in qtest.items():
        for key,v in outcomes(q).items():
            report(name,key,v)
            if name!='static': report(name,key+'_diff',v-cmp[key])
        # These are descriptive rates, restricted to the common series.
        for group,label in [(gg,'narrow'),(~gg,'wide')]:
            rate=np.mean([(te['ymin']>q)[(te['series']==s)&group].mean() for s in common])
            record(name,'rate_'+label,100*rate,np.nan,np.nan)
    # Paired narrow minus wide contrast, identical cluster/time weights for both rules.
    strata=np.vstack([w[None,:],W])
    group_diff=np.zeros((len(strata),2))
    total=np.zeros(len(strata))
    failure=100.*np.stack([te['ymin']>qtest[j] for j in ('static','two_ranks')],axis=1)
    for s in common:
        sj=te['series']==s
        wt=strata[:,sj].sum(axis=1)
        total+=wt
        for sign,group in [(1,gg),(-1,~gg)]:
            part=strata[:,sj&group]
            group_diff+=sign*wt[:,None]*(part@failure[sj&group])/part.sum(1,keepdims=True)
    group_diff/=total[:,None]
    for name,z in [('static',group_diff[:,0]),('two_ranks',group_diff[:,1]),('two_minus_static',group_diff[:,1]-group_diff[:,0])]:
        record(name,'narrow_minus_wide',z[0],*np.percentile(z[1:],[2.5,97.5]))
    c={j:crps(x,te['ymin']) for j,x in test.items()}
    report('two_ranks','crps_diff',c['two_ranks']-c['static'])
    report('two_ranks','crps',c['two_ranks'])
    report('static','crps',c['static'])
