"""Does repetition add anything to a comparison of the original scores?"""
import numpy as np
import pandas as pd
from scipy.special import expit
from windows import OUT

def probabilities(f,y,mask,precision):
    x=f[mask]
    scale=np.maximum(1.e-10,x.std(0))
    z=np.column_stack([np.ones(len(f)),(f-x.mean(0))/scale])
    d=z[mask]
    b=np.zeros(d.shape[1])
    reg=precision*np.diag([0.]+[1.]*(len(b)-1))
    # Newton iterations for a small logistic regression, unpenalised intercept.
    for _ in range(60):
        p=expit(d@b)
        grad=d.T@(p-y[mask])+reg@b
        if np.max(abs(grad))<1e-8: break
        h=d.T@((p*(1-p))[:,None]*d)+reg
        step=np.linalg.solve(h,grad)
        b-=step/max(1.,np.abs(step).max()/2)
    assert np.max(abs(grad))<1e-8
    return expit(z[~mask]@b)

def evaluate(name):
    t=pd.read_csv(OUT/f'{name}/tasks.csv').query("metric=='CRPS' and weighting=='natural'")
    u=t[t.arm=='native'].set_index('task')[['family','flag','margin']]
    q=t.pivot(index='task',columns='arm',values='penalty')
    x=u.join(q[['repeat3','repeat2','short']])
    assert len(x)==100 and x.family.nunique()==34
    y=x.flag.to_numpy(dtype=float)
    results=[]
    for penalty in [1.,.1,10.]:
        for label,cols in [('frequency',[]),('original',['margin']),('repeat',['repeat3']),
                  ('original and repeat',['margin','repeat3']),
                  ('all',['margin','repeat3','repeat2','short'])]:
            f=x[cols].to_numpy()
            p=np.full(len(y),np.nan)
            for family in x.family.unique():
                keep=x.family.to_numpy()!=family
                assert y[keep].sum()>0
                p[~keep]=probabilities(f,y,keep,penalty)
                if label=='frequency':np.testing.assert_allclose(p[~keep],y[keep].mean(),atol=1.e-8)
            assert np.isfinite(p).all()
            score=(y-p)**2
            base=pd.DataFrame({'family':x.family,'score':score}).groupby('family').mean()
            results.append(dict(model=name,penalty=penalty,inputs=label,tasks=len(x),flags=int(y.sum()),
                    brier=score.mean(),source_brier=base.score.mean()))
    return pd.DataFrame(results)

if __name__=='__main__':
    d=pd.concat([evaluate('analysis_256'),evaluate('analysis_moirai')],ignore_index=True)
    d.to_csv(OUT/'incremental.csv',index=False)
    print(d.round(4).to_string(index=False))

