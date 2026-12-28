import pandas as pd
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[5]/'results/experiments/icml_comparison/followup/alignment'
c=pd.read_csv(out/'cells.csv')
g=['data','mix','reg','seed','alignment']
a=c.assign(same=c.assigned==c.evaluated).groupby(g+['same']).gain.mean().unstack()
a.columns=['other','assigned']
a['difference']=a.assigned-a.other
m=pd.read_csv(out/'scores.csv')
score=m.groupby(g)[['original','later','reused','omitted']].mean()
b=a.join(score)
b['future_gain']=100*(1-b.later/b.original)
b.to_csv(out/'assignment.csv')
sumry=b.groupby(['data','mix','reg','alignment']).mean()
sumry.to_csv(out/'summary.csv')
print(sumry.round(4).to_string())
print(c.query("mix=='balanced' and reg==1 and assigned=='16:30'").groupby(['data','alignment','evaluated']).gain.mean().unstack().round(3))
print(m.query('reg==1').groupby(['data','mix','alignment','evaluated'])[['reused','omitted','later','original']].mean().round(3))
