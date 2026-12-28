import os
import pandas as pd, re, json, sys, numpy as np
S = os.environ.get('SCOUT_DOWNLOAD_DIR', '.')  # folder holding hf/ and pc/ as downloaded on 17 December 2026
s = pd.read_parquet(f'{S}/hf/submissions.parquet')
r = pd.read_parquet(f'{S}/hf/reviews.parquet', columns=['forum_id', 'rating'])
def num(x):
    m = re.match(r'\s*(-?\d+(\.\d+)?)', str(x))
    return float(m.group(1)) if m else np.nan
r['rt'] = r['rating'].map(num)
mr = r.groupby('forum_id')['rt'].mean()
s['mean_rating'] = s['id'].map(mr)
s['txt'] = (s['title'].fillna('') + ' ' + s['abstract'].fillna('') + ' ' + s['keywords'].map(lambda k: ' '.join(k) if k is not None else '')).str.lower()
print('rating values sample:', r['rating'].dropna().unique()[:8])
print('all submissions:', len(s), 'with reviews:', s['mean_rating'].notna().sum(), 'overall mean:', round(s['mean_rating'].mean(), 3), 'share>=3.0:', round((s['mean_rating'] >= 3.0).mean() / s['mean_rating'].notna().mean(), 3))
TS = r'time series|time-series|forecast|temporal data|sensor data|panel data|longitudinal'
themes = {
 'tabular foundation models / tabular ICL / PFN': r'tabular foundation model|tabpfn|prior-data fitted|prior-fitted|\bpfns?\b|tabular in-context|in-context learning (on|for) tab|tabicl',
 'relational foundation models / relational deep learning': r'relational foundation model|relational deep learning|relational database|relbench',
 'causal effect estimation with foundation models / in-context': r'(causal (effect|inference)|treatment effect).{0,200}(foundation model|in-context|prior-fitted|prior-data fitted|amortiz)|(foundation model|in-context|prior-fitted|prior-data fitted|amortiz).{0,200}(causal (effect|inference)|treatment effect)',
 'synthetic control / panel causal / interrupted time series / diff-in-diff': r'synthetic control|interrupted time series|difference-in-differences|causal impact|panel data.{0,80}causal|counterfactual (forecast|baseline)',
 'prediction-powered inference / ML-assisted statistical inference': r'prediction-powered|prediction powered|ppi\+\+|ml-assisted inference|surrogate.{0,40}valid (confidence|inference)',
 'unseen entities: new sites / stations / individuals / cold start (time series)': r'(unseen|new|unmonitored|ungauged|unobserved) (sites?|stations?|locations?|entities|individuals|subjects|users|buildings|units|sensors|regions)|cold[- ]start|zero-history',
 'epistemic vs aleatoric uncertainty (any)': r'epistemic',
 'epistemic + time series/forecast': None,
 'time-series anomaly detection': r'(time series|time-series).{0,80}anomaly|anomaly.{0,80}(time series|time-series)',
 'time-series foundation model (any mention)': r'time series foundation model|time-series foundation model|tsfm|foundation models? for time series',
 'benchmark contamination / leakage / fresh test data': r'contaminat|data leakage|test[- ]set leakage|benchmark leakage|leak-free|held-out private|live benchmark',
 'audit / evaluation fragility / researcher degrees of freedom': r'researcher degrees of freedom|multiverse|evaluation (artifact|fragil)|design choices.{0,60}evaluat|specification curve',
 'real-world deployment evidence (deployed / A/B / field trial)': r'deployed (in production|at scale|in a real|in real)|online a/b|a/b test|field (trial|experiment|deployment|study)|production deployment|real-world deployment',
 'proprietary / private real data mentioned': r'proprietary (data|dataset)|in-house (data|dataset)|private (real-world )?(dataset|cohort)|industrial dataset|internal dataset',
 'decision-focused / predict-then-optimize': r'decision-focused|decision focused|predict-then-optimi|predict then optimi|decision-aware|smart predict',
 'conformal prediction': r'conformal',
 'energy / power / electricity / buildings': r'electricity|power grid|power system|load forecast|smart meter|building energy|hvac|energy (system|storage|demand|consumption forecast)',
 'weather / climate forecasting': r'weather (forecast|predict)|climate (model|emulat|forecast)|numerical weather',
 'hierarchical / coherent forecasting': r'hierarchical (time series|forecast)|forecast reconciliation|coherent forecast',
 'scaling laws (any)': r'scaling law',
}
rows = []
rev = s[s['mean_rating'].notna()]
for k, rx in themes.items():
    if rx is None:
        m = rev['txt'].str.contains('epistemic') & rev['txt'].str.contains(TS)
    else:
        m = rev['txt'].str.contains(rx, regex=True)
    sub = rev[m]
    rows.append((k, len(sub), round(sub['mean_rating'].mean(), 2) if len(sub) else None, round(100 * (sub['mean_rating'] >= 3.0).mean(), 1) if len(sub) else None))
out = pd.DataFrame(rows, columns=['theme', 'n_submissions_with_reviews', 'mean_rating', 'pct_mean_ge_3'])
print(out.to_string(index=False))
out.to_csv('iclr2027_submission_theme_counts.csv', index=False)
# joint: time series x theme
print()
ts = rev[rev['txt'].str.contains(TS)]
print('time-series/forecast-related with reviews:', len(ts), 'mean', round(ts['mean_rating'].mean(), 2), 'pct>=3', round(100 * (ts['mean_rating'] >= 3.0).mean(), 1))
for k in ['causal effect estimation with foundation models / in-context', 'synthetic control / panel causal / interrupted time series / diff-in-diff', 'unseen entities: new sites / stations / individuals / cold start (time series)', 'real-world deployment evidence (deployed / A/B / field trial)', 'proprietary / private real data mentioned', 'decision-focused / predict-then-optimize', 'benchmark contamination / leakage / fresh test data', 'tabular foundation models / tabular ICL / PFN']:
    m = ts['txt'].str.contains(themes[k], regex=True)
    sub = ts[m]
    print(f'  TS x {k}: n={len(sub)} mean={round(sub["mean_rating"].mean(), 2) if len(sub) else None} pct>=3={round(100 * (sub["mean_rating"] >= 3.0).mean(), 1) if len(sub) else None}')
