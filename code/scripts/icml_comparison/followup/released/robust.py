"""Report flag contrasts, rank sensitivity and comparisons with native scores."""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from analysis import ARMS,COLS,cases,describe,groups
from windows import OUT

def detection(a):
    rows=[]
    for (weighting,metric),t in a.groupby(['weighting','metric']):
        base=t[t.arm=='native'].set_index('task')
        for k in ['repeat2','repeat3','short']:
            r=t[t.arm==k].set_index('task').loc[base.index]
            for label,score in [('native',base.margin),('relative',r.penalty),
                                 ('model',-r.gain25),('reference',-r.gain3)]:
                if label=='native' and k!='repeat2': continue
                z=score.to_numpy()
                for omit in ['none','two','shared']:
                    mask=np.ones(len(r),bool)
                    if omit=='two':mask=~r.family.isin(['kdd_cup_2022','proenfo'])
                    if omit=='shared' and 'shared' in r:mask=~r.shared
                    elif omit=='shared':continue
                    y=r.flag[mask].to_numpy(dtype=bool)
                    family=r.family[mask].to_numpy()
                    s=z[mask]
                    if not y.any() or y.all():continue
                    order=np.argsort(-s)
                    greater=(s[y,None]>s[~y][None,:])+.5*(s[y,None]==s[~y][None,:])
                    both=np.outer(pd.Series(family[y]).map(pd.Series(family[y]).value_counts()),
                                  pd.Series(family[~y]).map(pd.Series(family[~y]).value_counts()))
                    rows.append(dict(weighting=weighting,metric=metric,arm='native' if label=='native' else k,
                        score=label,exclusion=omit,tasks=len(s),flags=y.sum(),flagged_sources=len(set(family[y])),
                        auc=greater.mean(),auc_by_source=np.average(greater,weights=1/both),
                        first5=y[order[:5]].sum(),first10=y[order[:10]].sum(),
                        precision=y[order[:int(y.sum())]].mean()))
    return pd.DataFrame(rows)

def sensitivity(tab):
    rows=[]
    for (arm,metric,mode),a in tab.groupby(['arm','metric','weighting']):
        for name,sub in [('all',a),('without both',a[~a.family.isin(['kdd_cup_2022','proenfo'])]),
                ('without Boomlet',a[a.family!='boomlet']),('without largest 2 by absolute penalty',
                 a.loc[a.penalty.abs().rank(method='first',ascending=False)>2])]:
            for f in (True,False):
                t=sub[sub.flag==f]
                rows.append(dict(arm=arm,metric=metric,weighting=mode,sample=name,flag=f,tasks=len(t),sources=t.family.nunique(),
                    lead_pct=100*(1-np.exp(-t.margin.mean())),penalty_pct=100*np.expm1(t.penalty.mean()),
                    median_pct=100*np.expm1(t.penalty.median()),reversals=t.reversal.sum(),
                    large_reversals=t.decisive_reversal.sum(),wins=(t.margin>0).sum()))
    return pd.DataFrame(rows)

def public():
    primary=cases(256)
    small=cases(64)
    keys=['task','row','column','window']
    cols=[c+'_'+v for c in COLS for v in ['25','3']]
    m=small[keys+cols].merge(primary[keys+cols],on=keys,validate='1:1',suffixes=['_first','_full'])
    assert len(m)==len(small)
    print('max differences between task means on common cases')
    for col in ['native_25','native_3','repeat3_25','repeat3_3']:
        z=m.groupby('task')[[col+'_first',col+'_full']].mean()
        print(col,np.max(abs(z.iloc[:,0]/z.iloc[:,1]-1)))
    for cap in [64,256]:
        dest=OUT/f'analysis_{cap}'
        a=pd.read_csv(dest/'tasks.csv')
        detection(a).to_csv(dest/'flags.csv',index=False)
        sensitivity(a).to_csv(dest/'robustness.csv',index=False)

def check_moirai():
    # Precompute the direct forecasts on the same row, target and origin for both models.
    files=sorted((OUT/'fev_moirai_64').glob('*.csv'))
    assert len(files)==100,len(files)
    m=pd.concat([pd.read_csv(x,keep_default_na=False) for x in files])
    assert np.isfinite(m[COLS]).all().all() and (m[COLS]>=-1.e-10).all().all()
    m[COLS]=m[COLS].clip(lower=0.)
    a=cases(256)
    subset=a.groupby('task',sort=False).head(64)
    assert len(subset)==5930
    same=describe(subset,'natural','CRPS')
    detection(same).to_csv(OUT/'analysis_256/same_cases.csv',index=False)
    keys=['task','family','row','column','window','start','horizon','context','mean_abs','n']
    b=a[keys+['flag']+[c+'_3' for c in COLS]].merge(m,on=keys,how='inner',validate='one_to_one')
    b=b.rename(columns={**{c:c+'_25' for c in COLS},'flag':'timesfm_flag','moirai_flag':'flag'})
    assert set(zip(b.task,b.row,b.column,b.window))==set(zip(subset.task,subset.row,subset.column,subset.window))
    assert len(b)==5930 and b.groupby('task').flag.first().sum()==28
    d=pd.concat([describe(b,w,k) for w in ['natural','column'] for k in ['MAE','CRPS']])
    d=d.merge(b[['task','timesfm_flag']].drop_duplicates().rename(columns={'timesfm_flag':'shared'}),on='task',validate='many_to_one')
    dest=OUT/'analysis_moirai'
    dest.mkdir(exist_ok=True)
    detection(d).to_csv(dest/'flags.csv',index=False)
    sensitivity(d).to_csv(dest/'robustness.csv',index=False)
    d.rename(columns={'score25':'moirai','gain25':'gain_moirai'}).to_csv(dest/'tasks.csv',index=False)
    for k,t in [('all',d),('exclude_timesfm',d[~d.shared])]:
        z=groups(t)
        z.to_csv(dest/f'contrast_{k}.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--moirai',action='store_true')
    if p.parse_args().moirai: check_moirai()
    else: public()
