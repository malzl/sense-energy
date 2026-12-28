import json, re, os, warnings
warnings.filterwarnings('ignore')
S = os.environ.get('SCOUT_DOWNLOAD_DIR', '.')  # folder holding hf/ and pc/ as downloaded on 17 December 2026
TS = r'time series|time-series|forecast|temporal data|sensor data|panel data|longitudinal'
themes = {
 'tabular FM / tabular ICL / PFN': r'tabular foundation model|tabpfn|prior-data fitted|prior-fitted|\bpfns?\b|tabular in-context|in-context learning (on|for) tab|tabicl',
 'relational FM / relational deep learning': r'relational foundation model|relational deep learning|relational database|relbench',
 'causal effects with FM / in-context': r'(causal (effect|inference)|treatment effect).{0,200}(foundation model|in-context|prior-fitted|prior-data fitted|amortiz)|(foundation model|in-context|prior-fitted|prior-data fitted|amortiz).{0,200}(causal (effect|inference)|treatment effect)',
 'synthetic control / panel causal / ITS / DiD': r'synthetic control|interrupted time series|difference-in-differences|causal impact|panel data.{0,80}causal|counterfactual (forecast|baseline)',
 'prediction-powered / ML-assisted inference': r'prediction-powered|prediction powered|ppi\+\+|ml-assisted inference',
 'unseen entities / cold start': r'(unseen|new|unmonitored|ungauged|unobserved) (sites?|stations?|locations?|entities|individuals|subjects|users|buildings|units|sensors|regions)|cold[- ]start|zero-history',
 'epistemic uncertainty (any)': r'epistemic',
 'TS anomaly detection': r'(time series|time-series).{0,80}anomaly|anomaly.{0,80}(time series|time-series)',
 'TSFM (any mention)': r'time series foundation model|time-series foundation model|tsfm|foundation models? for time series',
 'contamination / leakage / fresh test': r'contaminat|data leakage|test[- ]set leakage|benchmark leakage|leak-free|held-out private|live benchmark',
 'audit / evaluation fragility': r'researcher degrees of freedom|multiverse|evaluation (artifact|fragil)|design choices.{0,60}evaluat|specification curve',
 'deployment evidence': r'deployed (in production|at scale|in a real|in real)|online a/b|a/b test|field (trial|experiment|deployment|study)|production deployment|real-world deployment',
 'proprietary / private data mentioned': r'proprietary (data|dataset)|in-house (data|dataset)|private (real-world )?(dataset|cohort)|industrial dataset|internal dataset',
 'decision-focused / predict-then-optimize': r'decision-focused|decision focused|predict-then-optimi|predict then optimi|decision-aware|smart predict',
 'conformal prediction': r'conformal',
 'energy / power / electricity / buildings': r'electricity|power grid|power system|load forecast|smart meter|building energy|hvac|energy (system|storage|demand|consumption forecast)',
 'weather / climate forecasting': r'weather (forecast|predict)|climate (model|emulat|forecast)|numerical weather',
 'hierarchical / coherent forecasting': r'hierarchical (time series|forecast)|forecast reconciliation|coherent forecast',
 'scaling laws (any)': r'scaling law',
}
def acc(st):
    st = (st or '').lower()
    return any(k in st for k in ['poster', 'spotlight', 'oral']) and 'reject' not in st
def top(st):
    st = (st or '').lower()
    return 'spotlight' in st or 'oral' in st
for v in ['iclr2026', 'icml2026', 'nips2026']:
    d = [p for p in json.load(open(f'{S}/pc/{v}.json')) if acc(p.get('status')) and 'workshop' not in (p.get('track') or '')]
    print(f'## {v}: accepted {len(d)}, top-tier {sum(top(p.get("status")) for p in d)} ({100*sum(top(p.get("status")) for p in d)/len(d):.1f}%)')
    for k, rx in themes.items():
        hits = [p for p in d if re.search(rx, ' '.join([p.get('title') or '', p.get('abstract') or '', p.get('keywords') or '']).lower())]
        t = [p for p in hits if top(p.get('status'))]
        print(f'  {k:<46} accepted={len(hits):>4}  top-tier={len(t):>3}')
