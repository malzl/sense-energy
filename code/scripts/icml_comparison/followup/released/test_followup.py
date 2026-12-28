"""Independently verify case alignment, score calculations and contrasts."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from windows import OUT, specs, candidates, SPECS
from inference import scores, forecast
from analysis import ARMS, describe, cases
from paired import paired, contrast
from known import panel

def test_observation_law():
    rng=np.random.default_rng(108)
    q=np.sort(rng.normal(size=(6,17,9)),axis=2)
    y=rng.normal(size=q.shape[:2])
    y[0,2]=np.nan
    paths=np.repeat(q,[3]+[2]*7+[3],axis=2)
    first=np.mean(abs(paths-y[...,None]),axis=2)
    second=0.5*np.mean(abs(paths[:,:,:,None]-paths[:,:,None,:]),axis=(2,3))
    cr=first-second
    expected=np.stack([np.nanmean(cr,axis=1),np.nanmean(abs(q[:,:,4]-y),axis=1)],1)
    np.testing.assert_allclose(scores(q,y),expected,atol=1.e-12)
    def same(rows,h):
        for row in rows:np.testing.assert_equal(row[::3],row[1::3])
        return np.repeat(q,3,axis=1)
    np.testing.assert_allclose(forecast(same,[np.arange(12)]*6,y,'repeat3'),expected)

def test_benchmark():
    a=pd.read_csv(OUT/'cases.csv')
    b=specs()
    assert len(a)==len(b)==100 and a.task.tolist()==b.task_name.tolist()
    np.testing.assert_array_equal(a.candidates,b.num_forecasts)
    assert a.candidates.sum()==235039
    assert a.n.sum()==5930
    assert b.flag.sum()==10 and b[b.flag].family.nunique()==5

def test_time_order():
    for name in ['SENSE','NESO']:
        z,g,d,s,j=paired(name)
        n=len(g)
        assert np.isfinite(z).all() and (s>0).all()
        assert z.shape==(2*n,864)
        if name=='NESO':assert n==160
        else: assert (n,len(set(j)),len(set(g)),len(set(d)))==(698,71,18,13)
    np.testing.assert_allclose(contrast(np.array([10,8,10,9])),[20,10,-10])

def test_controlled():
    for src,n in [('sense',77),('uci',80)]:
        d,g=panel(src)
        assert len(g)==n and d['full'].shape==(n,3,2)
        assert (d['full']>0).all()

def test_contrasts_by_hand():
    d=cases(64)
    t=describe(d,'natural','CRPS')
    y=t[t.arm=='repeat3'].set_index('task')
    for key in ('ETT_15T','fred_md_2025/cee','kdd_cup_2022_30T'):
        f=d[d.task==key]
        s=lambda k: f.n.dot(f[k])/f.n.sum()
        delta=np.log(s('repeat3_25')/s('native_25'))-np.log(s('repeat3_3')/s('native_3'))
        np.testing.assert_allclose(delta,y.loc[key].penalty)
    raw=y[y.flag].penalty.mean()-y[~y.flag].penalty.mean()
    c=pd.read_csv(OUT/'analysis_64/contrasts.csv')
    r=c.query('weighting=="natural" and target=="penalty" and units=="tasks" and metric=="CRPS" and arm=="repeat3" and sample=="all"')
    np.testing.assert_allclose(raw,r.effect.item())

def test_heldout_groups():
    a=pd.read_csv(OUT/'analysis_64/selection.csv')
    assert all(a.n_earlier.gt(0)&a.n_later.gt(0))
    assert a.loc[a.selected=='native','gain'].abs().max()==0.
    assert not set(['restaurant','redset_5T','redset_15T','redset_1H','ecdc_ili']) & set(a.task)


def test_primary_samples_and_rankings():
    full=cases(256)
    assert (len(full),full.n.sum())==(19934,1385251)
    keys=['task','row','column','window','start','horizon','context','n']
    small=full.groupby('task',sort=False).head(64)
    paths=sorted((OUT/'fev_moirai_64').glob('*.csv'))
    assert len(paths)==100
    moirai=pd.concat([pd.read_csv(x,keep_default_na=False) for x in paths])
    assert len(small.merge(moirai,on=keys,validate='one_to_one'))==len(moirai)==5930
    assert moirai.groupby('task').moirai_flag.first().sum()==28
    logs=[]
    for _,a in full.groupby('task'):
        value=lambda key: a.n.dot(a[key])
        ratio=lambda arm: value(arm+'_25')/value(arm+'_3')
        logs.append([a.flag.iloc[0],np.log(ratio('native')),np.log(ratio('repeat3'))])
    flag,u,v=np.asarray(logs).T
    f=flag.astype(bool)
    assert np.sum(u*v<0)==35 and np.sum((u*v<0)&(np.minimum(abs(u),abs(v))>np.log(1.05)))==10
    np.testing.assert_allclose(100*(1-np.exp([u[f].mean(),v[f].mean()])),[27.38,-4.05],atol=.01)
    interaction=(v-u)[f].mean()-(v-u)[~f].mean()
    assert abs(100*np.expm1(interaction)-48.5)<.05
    table=pd.read_csv(OUT/'analysis_256/calendar.csv').query("arm=='repeat3' and weighting=='natural' and eligible")
    assert len(table)==86
    assert ((table.first_native*table.first_alt<0)&(table.last_native*table.last_alt<0)&
            (table.last_native*table.first_native>0)).sum()==13

def test_full_dates():
    z,g,d,s,j=paired('SENSE',interval=2)
    assert (len(g),len(set(j)),len(set(g)),len(set(d)))==(4433,71,18,82)
    assert z.shape==(8866,864) and np.isfinite(z).all() and (s>0).all()
    for path in ['before_after.csv','before_after_all.csv']:
        tab=pd.read_csv(OUT/path)
        for _,rows in tab.groupby(['panel','metric']):
            a=rows.pivot(index='version',columns='period',values='estimate')
            np.testing.assert_allclose(a.after-a.before,a['after minus before'],atol=1.e-10)
            np.testing.assert_allclose(a.loc['2.5']-a.loc['3'],a.loc['2.5 minus 3'],atol=1.e-10)

def test_gift_task_scores():
    from gift import get_windows, BANK, DEST
    rows=pd.read_csv(OUT/'gift_scores.csv').query("metric=='CRPS' and arm=='repeat3'")
    a=rows[rows['model']=='25'].set_index('task')
    b=rows[rows['model']=='continuous'].set_index('task')
    assert len(a)==97 and a.examples.sum()==5139 and a['values'].sum()==1417353
    assert set(b.index)==set(a[a.steps*3<=1024].index)
    np.testing.assert_allclose(a.loc[b.index,'loss3'],b.loss3)
    ix=pd.read_csv(BANK/'index.csv')
    for s in ix.itertuples():
        x,y=get_windows(BANK/f'{s.id:03d}.npz')
        assert len(x)==s.n and y.shape==(s.n,s.horizon)
        for version in ['25','3']:
            c=pd.read_csv(DEST/f'{version}_{s.id:03d}.csv')
            np.testing.assert_array_equal(c.context,list(map(len,x)))
            np.testing.assert_array_equal(c.n,np.isfinite(y).sum(1))
            for col,k in [('base','native'),('loss','repeat3')]:
                np.testing.assert_allclose(a.loc[s.task,col+version],c.n.dot(c[k])/c.n.sum())
    summary=pd.read_csv(OUT/'gift_summary.csv')
    t=summary.query("metric=='CRPS' and arm=='repeat3' and scope=='all' and model=='25'").iloc[0]
    assert t.flips==((a.base25-a.base3)*(a.loss25-a.loss3)<0).sum()
    delta=np.log(a.loss25/a.base25)-np.log(a.loss3/a.base3)
    np.testing.assert_allclose(t.change,100*np.expm1(delta.mean()))
