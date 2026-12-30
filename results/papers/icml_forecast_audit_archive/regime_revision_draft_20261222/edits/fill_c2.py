"""Numbers for the default Chronos-2 passage, from the report's table and the fits."""
import sys
from pathlib import Path
import pandas as pd
T = str(Path(__file__).resolve().parents[5] / "results/experiments/icml_comparison/practice/tables") + "/"
d = pd.read_csv(T + "studies_chronos2.csv")
print(d.groupby(["src", "model", "arm", "share", "stage"]).size())
q = d[(d.arm == "early") & (d.stage == d.stage.max())].set_index(["src", "metric"])[["value", "lo", "hi", "min_run", "max_run"]]
for m in ("train", "held", "gap", "R_early", "R_late", "kept_late", "share_early", "out_early", "out_late", "gap_over_96", "held_over_96", "train_over_96", "kink_in", "kink_out"):
    for s in ("sense", "uci"):
        if (s, m) in q.index: print(f"{m:14s} {s:6s}", q.loc[(s, m)].round(3).to_dict())
f = pd.read_csv(T + "fits_chronos2.csv"); f["passes"] = 1000 * 256 / f.n
print(f.groupby("src").agg(n_min=("n", "min"), n_max=("n", "max"), low=("passes", "min"), high=("passes", "max"), fits=("n", "size")))
