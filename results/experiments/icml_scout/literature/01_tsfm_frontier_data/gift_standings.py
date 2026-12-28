"""Recompute GIFT-Eval aggregate scores from the public leaderboard repository
(huggingface.co/spaces/Salesforce/GIFT-Eval, results/<model>/all_results.csv and config.json).
MASE and CRPS (mean weighted quantile loss) of each of the 97 configurations are divided by Seasonal
Naive's value and aggregated with the geometric mean, as on the leaderboard.

usage: python gift_standings.py <results_dir> <out.csv>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

root, out = sys.argv[1:3]
M, C = "eval_metrics/MASE[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss"
rows, cfg = [], {}
for d in sorted(os.listdir(root)):
    f = os.path.join(root, d, "all_results.csv")
    if not os.path.isfile(f):
        continue
    t = pd.read_csv(f)
    t["folder"] = d
    rows.append(t)
    try:
        cfg[d] = json.load(open(os.path.join(root, d, "config.json")))
    except (OSError, ValueError):
        cfg[d] = {}
g = pd.concat(rows, ignore_index=True)
g["dataset"] = g["dataset"].str.strip()
pm = g.pivot_table(index="dataset", columns="folder", values=M, aggfunc="first")
pc = g.pivot_table(index="dataset", columns="folder", values=C, aggfunc="first")
gmean = lambda s: float(np.exp(np.log(s.dropna()).mean()))
t = pd.DataFrame({
    "CRPS_rel": pc.div(pc["Seasonal_Naive"], axis=0).apply(gmean),
    "MASE_rel": pm.div(pm["Seasonal_Naive"], axis=0).apply(gmean),
    "configs": pm.notna().sum(),
})
for field in ["model_type", "org", "testdata_leakage", "replication_code_available", "model_link"]:
    t[field] = [cfg.get(k, {}).get(field, "") for k in t.index]
t = t.sort_values("CRPS_rel")
t.insert(0, "rank_CRPS", range(1, len(t) + 1))
t.round(4).to_csv(out)
print(t.round(4).head(15).to_string())
