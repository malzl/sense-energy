"""Descriptive differences in transformations, forecasts and benchmark flags."""
import numpy as np
import pandas as pd
from windows import OUT, BASE, specs

ARMS=['native','repeat2','repeat3','short']
COLS=ARMS+[c+'_mae' for c in ARMS]

def cases(count=64):
    by_version=[]
    for v in ['25','3']:
        files=sorted((OUT/f'fev_{v}_{count}').glob('*.csv'))
        assert len(files)==100, (v,len(files))
        frame=pd.concat([pd.read_csv(p,keep_default_na=False) for p in files],ignore_index=True)
        assert frame.version.eq(int(v)).all()
        assert np.isfinite(frame[COLS]).all().all() and (frame[COLS]>=-1.e-10).all().all()
        frame[COLS]=frame[COLS].clip(lower=0.)
        by_version.append(frame.drop(columns='version'))
    key=['task','family','flag','row','column','window','start','horizon','context','mean_abs','n']
    a,b=by_version
    pd.testing.assert_frame_equal(a[key],b[key])
    assert a.task.nunique()==100 and a.family.nunique()==34
    assert (a.groupby('task').size()<=count).all()
    if count==64: assert len(a)==5930
    assert a.groupby("task").flag.first().sum()==10
    return a.merge(b,how='inner',on=key,suffixes=['_25','_3'],validate='one_to_one')

def weights(frame,how):
    if how=='natural':
        return frame.n.to_numpy(dtype=float)
    if how=='equal':
        return np.ones(len(frame))
    # Equal weight on each target column for tasks with different physical units.
    # Normalise by available pre-forecast magnitude. Constant zero history is
    # handled at column level and excluded in the per-case scale sensitivity.
    if how=='hist':
        return np.divide(1.,frame.mean_abs.to_numpy(dtype=float),
                    out=np.zeros(len(frame)),where=frame.mean_abs.to_numpy()>0.)
    assert how=='column'
    size=frame.groupby('column').mean_abs.transform('sum').to_numpy()
    return np.divide(1.,size,out=np.zeros_like(size),where=size>0.)

def metrics(frame,how,metric):
    q=weights(frame,how)
    assert q.sum()>0
    suff='_mae' if metric=='MAE' else ''
    return np.array([np.average(frame[[k+suff+'_'+v for k in ARMS]].values,axis=0,weights=q)
                     for v in ('25','3')])

def describe(frame,how,metric):
    rows=[]
    for name,f in frame.groupby('task',sort=False):
        loss=metrics(f,how,metric)
        assert (loss>0).all(),(name,loss)
        a,b=loss
        for j,k in enumerate(ARMS):
            # Positive margin means 2.5 had lower error. A positive penalty
            # means that the transformation erodes this advantage.
            m=np.log(b[j]/a[j])
            p=np.log(a[j]/a[0])-np.log(b[j]/b[0])
            assert abs(m+p-np.log(b[0]/a[0]))<1e-10
            rows.append(dict(task=name,flag=f.flag.iloc[0],family=f.family.iloc[0],metric=metric,
                   arm=k,weighting=how,cases=len(f),horizon=int(f.horizon.iloc[0]),origins=f.window.nunique(),
                   retained=int((weights(f,how)>0).sum()),margin=m,penalty=p,
                   gain25=100*(1-a[j]/a[0]),gain3=100*(1-b[j]/b[0]),score25=a[j],score3=b[j],
                   reversal=(b[j]-a[j])*(b[0]-a[0])<0,
                   decisive_reversal=(b[j]-a[j])*(b[0]-a[0])<0 and
                                      min(abs(m),abs(m+p))>np.log(1.05)))
    return pd.DataFrame(rows)

def groups(table):
    # The same source weight applies on both sides when a family has both flags.
    rows=[]
    for (arm,metric,how),a in table.groupby(['arm','metric','weighting']):
        for units in ['tasks','sources','within']:
            if units=='tasks':
                x=a.copy()
            else:
                x=a.groupby(['family','flag'])[['penalty','margin']].mean().reset_index()
                if units=='within':
                    x=x[x.groupby('family').flag.transform('size')==2]
            for sample,excluded in [('all',[]),('without KDD',['kdd_cup_2022']),
                   ('without ProEnFo',['proenfo']),('without both',['kdd_cup_2022','proenfo'])]:
                xx=x[~x.family.isin(excluded)]
                if xx.flag.nunique()!=2: continue
                ix,g=np.unique(xx.family,return_inverse=True)
                w=np.random.default_rng(128117).exponential(size=(4999,len(ix)))[:,g]
                w=np.vstack([np.ones(len(g)),w])
                for name in ['margin','penalty']:
                    val=xx[name].to_numpy()
                    ratio=[]
                    for label in [True,False]:
                        j=xx.flag.to_numpy()==label
                        ratio.append(w[:,j]@val[j]/w[:,j].sum(1))
                    eff=ratio[0]-ratio[1]
                    l,h=np.percentile(eff[1:],[2.5,97.5])
                    rows.append(dict(arm=arm,metric=metric,weighting=how,units=units,sample=sample,target=name,
                           flagged_tasks_or_sources=xx.flag.sum(),unflagged_tasks_or_sources=(~xx.flag).sum(),
                           flagged_log=ratio[0][0],other_log=ratio[1][0],effect=eff[0],low=l,high=h,
                           percent=100*np.expm1(eff[0]),low_pct=100*np.expm1(l),high_pct=100*np.expm1(h)))
    return pd.DataFrame(rows)

def selection(frame):
    rows=[]
    for task in specs().itertuples():
        assert task.window_step_size>=task.horizon
        f=frame[frame.task==task.task_name]
        cut=task.num_windows//2
        if not (cut>0 and (f.window<cut).any() and (f.window>=cut).any()):continue
        # A relative window index alone does not impose a calendar split for ragged panels.
        dates=f.groupby('window').start
        if dates.nunique().max()>1 or not dates.first().is_monotonic_increasing: continue
        earlier,later=f[f.window<cut],f[f.window>=cut]
        assert earlier.start.max()<later.start.min()
        for how in ['natural','column']:
            a=metrics(earlier,how,'CRPS')[:,:3]
            b=metrics(later,how,'CRPS')[:,:3]
            assert (b>0).all()
            j=a.argmin(axis=1)
            for i,v in enumerate(['25','3']):
                rows.append(dict(task=task.task_name,family=task.family,flag=task.flag,weighting=how,version=v,
                   n_earlier=len(earlier),n_later=len(later),selected=ARMS[j[i]],native=b[i,0],chosen=b[i,j[i]],
                   best=b[i].min(),gain=100*(1-b[i,j[i]]/b[i,0])))
    return pd.DataFrame(rows)

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=256)
    args=parser.parse_args()
    dest=OUT/f'analysis_{args.count}'
    dest.mkdir(exist_ok=True)
    frame=cases(args.count)
    print(len(frame),frame.n.sum())
    out=pd.concat([describe(frame,how,metric) for how in ['natural','column','hist','equal'] for metric in ['CRPS','MAE']])
    out.to_csv(dest/'tasks.csv',index=False)
    summ=groups(out)
    summ.to_csv(dest/'contrasts.csv',index=False)
    sub=out.query("weighting=='natural' and metric=='CRPS'")
    sub.groupby(['family','flag','arm'])[['margin','penalty','gain25','gain3']].mean().reset_index().to_csv(dest/'families.csv',index=False)
    print(sub.groupby(['flag','arm'])[['reversal','decisive_reversal']].sum())
    print(summ.query("sample=='all' and units=='tasks' and metric=='CRPS' and weighting=='natural'").round(3).to_string(index=False))
    s=selection(frame)
    s.to_csv(dest/'selection.csv',index=False)
    for k,t in s.groupby(['weighting','version']):
        print(k,len(t),t.selected.value_counts().to_dict(),100*(1-np.exp(np.log(t.chosen/t.native).mean())))
if __name__=='__main__':main()

