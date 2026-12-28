"""Recompute the fev-bench leaderboard from the public results CSVs of github.com/autogluon/fev
(benchmarks/fev_bench/results). Mirrors fev.analysis.leaderboard as called by the official
scripts/generate_fev_bench_figures.py: errors relative to Seasonal Naive, entries flagged
trained_on_this_dataset replaced by Chronos-Bolt, clipped to [0.01, 100], failures imputed with 1.0,
skill = 1 - geometric mean, win rate = mean share of other models beaten (ties count half).

usage: python fev_standings.py <results_dir> <models.yaml> <out.csv>
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml

res_dir, models_yaml, out = sys.argv[1:4]
BASE, LEAK = "Seasonal Naive", "Chronos-Bolt"
files = sorted(glob.glob(os.path.join(res_dir, "*.csv")))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
meta = yaml.safe_load(open(models_yaml))
key2name = {os.path.basename(f)[:-4]: pd.read_csv(f, usecols=["model_name"]).model_name.iloc[0] for f in files}
info = {key2name[k]: v for k, v in meta.items() if k in key2name and isinstance(v, dict)}

cols = {}
for metric in ["SQL", "MASE"]:
    err = df.pivot_table(index="task_name", columns="model_name", values=metric, aggfunc="first")
    leak = df.pivot_table(index="task_name", columns="model_name", values="trained_on_this_dataset", aggfunc="first")
    leak = leak.reindex_like(err)
    leak = leak.where(leak.notna(), False).astype(bool)
    rel = err.div(err[BASE], axis=0)
    for m in rel.columns:
        hit = leak[m].to_numpy()
        if hit.any():
            rel.loc[hit, m] = rel.loc[hit, LEAK]
    fails = rel.isna().sum()
    rel = rel.clip(0.01, 100).fillna(1.0)
    a = rel.to_numpy()
    n = a.shape[1]
    wins = (a[:, :, None] < a[:, None, :]).astype(float) + 0.5 * (a[:, :, None] == a[:, None, :])
    cols[f"{metric}_skill_pct"] = pd.Series(100 * (1 - np.exp(np.log(a).mean(0))), index=rel.columns)
    cols[f"{metric}_win_rate_pct"] = pd.Series(100 * ((wins.sum(2) - 0.5) / (n - 1)).mean(0), index=rel.columns)
    cols["leakage_pct"] = 100 * leak.mean(0)
    cols["failed_tasks"] = fails
t = pd.DataFrame(cols).sort_values("SQL_skill_pct", ascending=False)
t.insert(0, "rank_SQL_skill", range(1, len(t) + 1))
for field in ["organization", "model_type", "zero_shot", "commercial_use", "hidden", "url"]:
    t[field] = [info.get(m, {}).get(field, "") for m in t.index]
t.round(2).to_csv(out)
print(t.round(2).head(20).to_string())
