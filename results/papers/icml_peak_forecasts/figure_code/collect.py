"""Combine the reported panel results for plotting. Run from a full research checkout."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).parent.resolve()
j=root.parents[2]/'experiments'/'icml_discovery'
b=pd.read_csv(j/'review/budget.csv')
w=pd.read_csv(j/'review/weekly.csv')
c=pd.read_csv(j/'review/conflict.csv')
m=pd.read_csv(j/'budget_controls/tasks.csv')
assert list(b.task)==list(w.task)==list(c.task)
extra=[]
for row in b.itertuples():
    d=pd.read_csv(j/'schedules'/f'{row.task}_chronos_scores.csv')
    a=d.query('method=="budget" and metric=="ramp" and ref=="free"').iloc[0]
    assert np.isclose(a['mean'],row.budget)
    extra.append(dict(task=row.task,free=a.ref_mean,versus=a['diff'],wins=a.negative))
e=pd.DataFrame(extra)
x=b.merge(w[['task','changed','strict','share_box','share_budget','realised','realised_lo','realised_hi']]).merge(c.rename(columns={'free':'conflict_free'})).merge(m[['task','joint_control_ref_mean','scalar_ref_mean']]).merge(e)
assert (x.weeks==x.origins).all()
assert x.wins.sum()==19
x.to_csv(root/'panels.csv',index=False)
for a in x.itertuples():
    print(f'{a.label} & {a.series} & {a.weeks:,} & {a.history:.3f} & {a.joint_control_ref_mean:.3f} & {a.scalar_ref_mean:.3f} & {a.free:.3f} & {a.budget:.3f} & {a.skill:.1f} '+r'\\')
print(x[['changed','strict','share_box','share_budget','free_skill','loss90_skill']].median())
u=x[['task','label','history','budget']].rename(columns={'budget':'score_fixed','history':'score_history'}).copy()
extra=[]
for task, name in [('sites','Clinical sites, week'),('trusts','Trust totals, week'),('nhs','Clinical sites, day'),('portugal_weekly_original','Portugal, same'),('portugal_weekly_additional','Portugal, additional')]:
    if 'portugal' in task:
        s=pd.read_csv(j/'portugal_weekly'/f'{task}_chronos_budget.csv')
    else:
        s=pd.read_csv(j/'clinical_weekly'/f'{task}_budget_controls.csv').query('sample=="full"')
    fit=s.query('ref=="history" and method=="joint_fit" and metric=="ramp"').iloc[0]
    extra.append(dict(task=task,label=name,score_history=fit.ref_mean,score_fixed=fit['mean']))
u=pd.concat([u,pd.DataFrame(extra)],ignore_index=True)
u.to_csv(root/'scores.csv',index=False)
