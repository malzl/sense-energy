"""Recompute the TIME leaderboard from the public results dataset Real-TSF/TIME-Output
(results/<model>/<dataset>/<freq>/<horizon>/metrics.npz). As in the leaderboard Space (src/utils.py,
src/leaderboard.py): task value = nanmean of the window-level metric, divided by seasonal_naive's
value for the same task, aggregated with the geometric mean over tasks.

usage: python time_standings.py <results_dir> <out.csv>
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml

root, out = sys.argv[1:3]
rows, meta = [], {}
for model in sorted(os.listdir(root)):
    mdir = os.path.join(root, model)
    if not os.path.isdir(mdir):
        continue
    try:
        meta[model] = yaml.safe_load(open(os.path.join(mdir, "metadata.yaml"))) or {}
    except OSError:
        meta[model] = {}
    for dirpath, _, files in os.walk(mdir):
        if "metrics.npz" not in files:
            continue
        task = os.path.relpath(dirpath, mdir)
        try:
            z = np.load(os.path.join(dirpath, "metrics.npz"), allow_pickle=False)
            rows.append({"model": model, "task": task,
                         "MASE": float(np.nanmean(z["MASE"])), "CRPS": float(np.nanmean(z["CRPS"]))})
        except Exception as e:  # unreadable or partial file
            print("skip", model, task, type(e).__name__)
df = pd.DataFrame(rows)
res = {}
for metric in ["CRPS", "MASE"]:
    p = df.pivot_table(index="task", columns="model", values=metric, aggfunc="first")
    rel = p.div(p["seasonal_naive"], axis=0)
    res[f"{metric}_rel"] = rel.apply(lambda s: float(np.exp(np.log(s.dropna()).mean())))
    res["tasks"] = p.notna().sum()
t = pd.DataFrame(res).sort_values("CRPS_rel")
t.insert(0, "rank_CRPS", range(1, len(t) + 1))
t["name"] = [meta.get(m, {}).get("name", "") for m in t.index]
t["organization"] = [meta.get(m, {}).get("organization", "") for m in t.index]
for tag in ["agentic", "ensemble", "zero-shot", "closed-api"]:
    t[tag] = [(meta.get(m, {}).get("tags") or {}).get(tag, "") for m in t.index]
t.round(4).to_csv(out)
pd.set_option("display.width", 250)
print("tasks:", df.task.nunique(), "models:", df.model.nunique())
print(t.round(4).to_string())
