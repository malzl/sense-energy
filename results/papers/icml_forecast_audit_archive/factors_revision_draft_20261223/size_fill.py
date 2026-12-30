"""Every number that the text needs from study L and from the level of error. Prints them, changes nothing."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
E = str(Path(__file__).resolve().parents[4] / "results/experiments/icml_comparison/practice/tables") + "/"
NAME = {"bolt": "Chronos-Bolt Tiny", "t3": "TimesFM 3.0", "t0": "T0 gamma", "tfm25": "TimesFM 2.5"}
d = pd.read_csv(E + "size_terms.csv")
q = d[(d.trained != "early") & (d.passes == d.groupby(["model", "src", "trained"]).passes.transform("max"))].set_index(["model", "src"])
rho = lambda a, b: spearmanr(a, b).statistic
clear = [i for i in (("t0", "cases"), ("t3", "cases"), ("tfm25", "gfc12")) if i in q.index]
print("cases", len(q), "missing", [i for i in (("t0", "cases"), ("t3", "cases"), ("tfm25", "gfc12")) if i not in q.index])
lost = 100 - q.kept
print("criterion 1: estimated share lost, clear cases", lost.loc[clear].round(1).to_dict(), "median of all", round(lost.median(), 1), "->", bool((lost.loc[clear] > lost.median()).all()))
print("  measured share lost, clear cases", (100 - q.measured_kept.loc[clear]).round(1).to_dict(), "median", round((100 - q.measured_kept).median(), 1))
print("criterion 2: rank correlation of the shares", round(rho(q.kept, q.measured_kept), 2), "of the biases", round(rho(q.bias, q.measured_bias), 2))
print("clear cases, estimated and measured bias", q.loc[clear, ["bias", "bias_lo", "bias_hi", "measured_bias", "measured_lo", "measured_hi"]].round(1).to_string())
for m, g in q.groupby("model"):
    inside = ((g.kept_lo <= g.measured_kept_hi) & (g.kept_hi >= g.measured_kept_lo)).sum(), ((g.bias_lo <= g.measured_hi) & (g.bias_hi >= g.measured_lo)).sum()
    print(f"{NAME[m]:18s} n={len(g)} rank corr share {rho(g.kept, g.measured_kept):.2f} bias {rho(g.bias, g.measured_bias):.2f} | median error of the share {(g.kept - g.measured_kept).abs().median():.0f} points | "
          f"three largest targets {g.top3.min():.0f} to {g.top3.max():.0f} %, median {g.top3.median():.0f} | width of the interval of the share: median {(g.kept_hi - g.kept_lo).median():.0f}, largest {(g.kept_hi - g.kept_lo).max():.0f} | overlap share {inside[0]}, bias {inside[1]} | sign agrees {(np.sign(g.bias) == np.sign(g.measured_bias)).sum()}")
print("overlap of all: share", int(((q.kept_lo <= q.measured_kept_hi) & (q.kept_hi >= q.measured_kept_lo)).sum()), "bias", int(((q.bias_lo <= q.measured_hi) & (q.bias_hi >= q.measured_lo)).sum()), "sign agrees", int((np.sign(q.bias) == np.sign(q.measured_bias)).sum()))
e = d[d.trained == "early"].assign(ratio=lambda x: x.bias / x.measured_bias)
print("TimesFM 2.5 trained at one origin, estimated / measured bias", e.groupby("src").ratio.agg(["min", "max"]).round(2).to_dict("index"))
r = q[q.index.get_level_values(0) == "tfm25"]
print("random origins, share with nine and with two training origins", r[["kept", "kept_ends"]].round(1).to_dict("index"))
lev = pd.read_csv(E + "bias_level.csv").set_index(["sample", "model"])
print("level of error", lev.round(2).to_dict("index"))
