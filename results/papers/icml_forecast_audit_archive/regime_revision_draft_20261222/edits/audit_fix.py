"""Audit: clearer wording for uncertain codes, better evidence links, how NeuralForecast validates."""
import csv, sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
A = '/home/malzn/sense-energy/results/experiments/icml_comparison/practice/audit/libraries.csv'
rows = list(csv.DictReader(open(A, newline='')))
fields = list(rows[0])
by = {r['library']: r for r in rows}
assert len(rows) == 15

def link(lib, field, new):
    """Replace the link of one field, or add it."""
    parts = [p.split(': ', 1) for p in by[lib]['urls'].split(' ; ')]
    names = [p[0] for p in parts]
    if field in names: parts[names.index(field)][1] = new
    else: parts.append([field, new])
    by[lib]['urls'] = ' ; '.join(': '.join(p) for p in parts)

G = 'https://github.com/'
darts = G + 'unit8co/darts/blob/0.48.1/darts/models/forecasting/'
link('darts', 'fixed_origin_option', darts + 'torch_forecasting_model.py#L1036-L1039')
link('darts', 'scores_fitted_model_on_training_dates', darts + 'forecasting_model.py#L729-L731')
link('gluonts', 'windows_default', G + 'awslabs/gluonts/blob/v0.17.0/src/gluonts/torch/model/deepar/estimator.py#L226-L228')
link('autogluon.timeseries', 'windows_default', G + 'autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/utils.py#L110-L114')
link('mlforecast', 'windows_default', G + 'Nixtla/mlforecast/blob/v1.1.0/mlforecast/core.py#L896-L900')
link('mlforecast', 'fixed_origin_option', G + 'Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L376-L392')
link('sktime', 'scores_fitted_model_on_training_dates', G + 'sktime/sktime/blob/v1.3.0/sktime/forecasting/base/_base.py#L2544-L2546')
nf = by['neuralforecast']
add = (' Validation windows use the step_size of the model as well, so a configuration with step_size = horizon is also '
       'validated at one origin per day [READ, confirmed by running the library on 23 December 2026].')
if 'Validation windows use' not in nf['windows_default']: nf['windows_default'] += add
link('neuralforecast', 'validation_windows', G + 'Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L1422-L1423')
with open(A, 'w', newline='') as f:
    w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)

a = Doc(D + 'app_audit.tex')
a.sub(r''' Two of the four studies that we coded as training at one fixed origin fine-tune foundation models and say so only indirectly.''',
r'''

Four studies are coded as training at one fixed origin. Two of them fit a separate model to each hour or block of hours, with one row per day. The other two fine-tune foundation models and give a spacing of one or four days without saying that it holds for the training windows. A second AI agent, which did not know the codes, read the four texts again and also found the spacing unclear in these two. A stricter reader would code them as not stated.''')
a.sub(r'''Four libraries expose the spacing of training windows as an argument, and a spacing of one day leaves a single origin.''',
r'''Four libraries expose the spacing of training windows as a general argument, as do two of the model wrappers in sktime, and a spacing of one day leaves a single origin.''')
a.sub(r'''For hourly data and a horizon of 24 hours, half of the trials would then be expected to train at one origin per day.''',
r'''For hourly data and a horizon of 24 hours, half of the trials would then be expected to train at one origin per day. The library validates each trial at the spacing at which it was trained, so these trials are also judged at that origin only.''')
a.sub(r'''AutoGluon-TimeSeries 1.6.4 & Random origins''', r'''AutoGluon-TimeSeries 1.6.4, Chronos & Random origins''')
a.save()
m = Doc(D + 'paper/main.tex')
m.sub(r'''Four libraries can space training windows a day apart, nine can score''', r'''At least four libraries can space training windows a day apart, nine can score''')
m.save()
