"""Numbers for the paragraph on the size of the gap estimated from gradients. Usage: python gradient_numbers.py gradients.csv"""
import sys
import numpy as np
import pandas as pd
d = pd.read_csv(sys.argv[1])
print(sorted(d.kind.unique()), {m: g.src.nunique() for m, g in d.groupby("model")})
for kind in ("mean",):
    q = d[d.kind == kind].copy()
    q["ratio"] = q.gap / q.measured_gap
    q["r_early"], q["r_late"] = q.R_early / q.measured_early, q.R_late / q.measured_late
    q["kept"], q["kept_m"] = q.R_late / q.R_early, q.measured_late / q.measured_early
    t = q.groupby(["model", "passes"]).agg(n=("ratio", "size"), median=("ratio", "median"), low=("ratio", "min"), high=("ratio", "max"), sign=("gap", lambda x: (x > 0).sum()),
                                           early=("r_early", "median"), late=("r_late", "median"), kept=("kept", "median"), kept_measured=("kept_m", "median"))
    print(kind); print(t.round(2).to_string())
    print("rank correlation of estimated and measured gap over the datasets:")
    print(q.groupby(["model", "passes"])[["gap", "measured_gap"]].apply(lambda g: g.corr("spearman").iloc[0, 1]).unstack().round(2).to_string())
    print("within a factor of three:", q.assign(ok=(q.ratio > 1 / 3) & (q.ratio < 3)).groupby(["model", "passes"]).ok.sum().unstack().to_string())
    e = q[q.model != "bolt"]
    print(e.pivot_table(index=["model", "src"], columns="passes", values="ratio").round(2).to_string())
    print(e.pivot_table(index=["model", "src"], columns="passes", values="measured_gap").round(2).to_string())
