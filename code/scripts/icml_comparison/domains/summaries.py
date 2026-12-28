"""Descriptive comparisons across the fixed set of eight datasets. No pooled standard errors."""

from pathlib import Path
import numpy as np
import pandas as pd

p = Path(__file__).resolve().parents[4] / "results/papers/icml_forecast_domains/tables"
d = pd.read_csv(p / "estimates.csv")
s = pd.read_csv(p / "sensitivity.csv")
comp = pd.read_csv(p / "comparisons.csv")
v = pd.read_csv(p / "validation.csv")
samples = pd.read_csv(p / "samples.csv")
assert len(comp) == 24 and len(v) == 960
print("records", samples[["early_targets", "later_targets"]].sum().to_list())
print(
    comp[
        [
            "dataset",
            "model",
            "training",
            "withheld",
            "gap_early_only",
            "gap_alternating",
            "gain_early",
            "gain_update",
        ]
    ]
    .round(2)
    .to_string(index=False)
)


def part(frame, selector):
    return frame.query(selector).set_index(["source", "model"]).sort_index()


rows = []
for stage in ["selected", "1", "2", "4", "8", "16", "shared", "early_selection"]:
    view = d[d.stage == stage]
    for metric in ["gap_pp", "difference"]:
        a = part(view, f'arm=="fixed" and metric=="{metric}"')
        b = part(view, f'arm=="alternate" and metric=="{metric}"')
        c = part(view, f'arm=="contrast" and metric=="{metric}"')
        assert len(a) == len(b) == len(c) == 24
        z = [
            stage,
            metric,
            (a.value > 0).sum(),
            (a.lo > 0).sum(),
            (a.min_run > 0).sum(),
            a.value.median(),
            b.value.abs().median(),
            (a.value.abs() > b.value.abs()).sum(),
            (c.lo > 0).sum(),
        ]
        rows.append(z)
summary = pd.DataFrame(
    rows,
    columns="choice metric positive positive_low positive_all_reps median_signed_fixed median_abs_alternating closer paired_low_positive".split(),
)
summary.to_csv(p / "epochs.csv", index=False)
print(summary.round(2).to_string(index=False))
for key in [
    "training",
    "withheld",
    "gap_early_only",
    "gap_alternating",
    "reduction_in_gap",
    "gain_early",
    "gain_update",
]:
    print(
        key,
        "min, med, max",
        np.round([comp[key].min(), comp[key].median(), comp[key].max()], 2),
        "pos, lo+, hi-",
        (comp[key] > 0).sum(),
        (comp[key + "_lo"] > 0).sum(),
        (comp[key + "_hi"] < 0).sum(),
    )
print(
    "reversal, strict",
    ((comp.training < 0) & (comp.withheld > 0)).sum(),
    ((comp.training_hi < 0) & (comp.withheld_lo > 0)).sum(),
)
print(
    "dates only, positive intervals",
    s.query('weights=="dates_only" and lo>0').groupby("metric").size().to_dict(),
)
print(
    "initial weights selected", v.query("selected==0").groupby(["source", "arm"]).size().to_dict()
)
for a in ["fixed", "alternate"]:
    for k in ["gain_early", "gain_midnight", "benefit"]:
        vals = d[(d.stage == "later") & (d.arm == a) & (d.metric == k)]
        print(
            "later",
            a,
            k,
            "pos, lo+, hi-",
            (vals.value > 0).sum(),
            (vals.lo > 0).sum(),
            (vals.hi < 0).sum(),
        )
print("max absolute discrepancy", comp.gap_alternating.abs().max())
print(
    "mean absolute discrepancy",
    comp[["gap_early_only", "gap_alternating"]].abs().mean().round(3).to_dict(),
)
