"""Compare factors.csv with the estimates and intervals published before: same losses, same draws, same numbers.

    python check_factors.py
"""

import numpy as np
import pandas as pd
from factors import OUT, ROOT

PAPER = ROOT / "results/papers/icml_forecast_audit/replication"


def compare(name, new, old, keys, tol=2e-4):
    """old: keys + value, lo, hi. Every published row with these keys must be found and agree."""
    m = old.merge(new, on=keys, suffixes=("_old", ""), how="left", validate="1:1")
    assert len(m) and m.value.notna().all(), (name, m[m.value.isna()].head())
    worst = max(np.nanmax(np.abs(m[c] - m[f"{c}_old"]) / np.maximum(1, np.abs(m[f"{c}_old"]))) for c in ("value", "lo", "hi"))
    print(f"{name:12s}{len(m):6d} published rows, largest difference {worst:.1e}")
    assert worst < tol, m


def main():
    d = pd.concat([pd.read_csv(OUT / f) for f in ("factors.csv", "factors_grid.csv.gz")])
    key = ["study", "src", "model", "trained", "setting", "axis", "passes"]
    d = pd.concat([d[key].assign(metric=m, value=d[m], lo=d[f"{m}_lo"], hi=d[f"{m}_hi"]) for m in ("train", "held", "gap")])
    v = pd.read_csv(PAPER / "tables/issue_values.csv")
    v = v[(v.extra == 15) & v.metric.isin(["train", "held", "gap"]) & (v.arm != "initial")]
    v = v.rename(columns={"mean": "value"}).assign(
        model=v.model.replace("bolt", "bolt_tiny"), trained=v.arm.map(dict(incumbent="early", midnight="late", uniform="random", native="windows")))
    keys = ["src", "model", "trained", "metric"]
    compare("main", d[d.study == "main"], v[[*keys, "value", "lo", "hi"]], keys)

    s = pd.concat([pd.read_csv(OUT / f"studies_{k}.csv") for k in ("default", "passes", "sizes", "chronos2", "scratch")])
    s = s[(s.stage > 0) & s.metric.str.fullmatch(r"(train|held|gap)(_over_\d+)?")]
    s = s.assign(axis=np.where(s.metric.str.contains("over"), "context " + s.metric.str.extract(r"(\d+)$")[0], "origin"),
                 metric=s.metric.str.split("_").str[0], trained=s.arm)
    s["passes"] = np.where(s.study.isin(["passes", "sizes", "scratch"]), 2.0 ** (s.stage - 1), 0)
    s["setting"] = np.where(s.study.isin(["passes", "sizes"]), s.share.map("{:g} of the days".format), "")
    keys = ["study", "src", "model", "trained", "axis", "metric", "passes", "setting"]
    new = d[d.study.isin(s.study.unique())].copy()
    new.loc[~new.study.isin(["passes", "sizes", "scratch"]), "passes"] = 0
    new.loc[~new.study.isin(["passes", "sizes"]), "setting"] = ""
    compare("practice", new, s[[*keys, "value", "lo", "hi"]], keys)

    t = pd.read_csv(OUT / "studies_trees.csv")
    t = t[t.metric.isin(["train", "held", "gap"])].assign(setting=lambda x: x.arm)
    compare("trees", d[d.study == "trees"], t[["src", "setting", "metric", "value", "lo", "hi"]], ["src", "setting", "metric"])

    c = pd.read_csv(OUT / "confirm.csv")
    c = c[(c.passes > 0) & c.metric.isin(["train", "held", "gap", *(f"{m}_other" for m in ("train", "held", "gap"))])]
    c = c.assign(setting=np.where(c.metric.str.endswith("other"), "seven zones", "all"), metric=c.metric.str.split("_").str[0], trained=c.arm)
    keys = ["src", "trained", "setting", "passes", "metric"]
    compare("confirm", d[d.study == "confirm"], c[[*keys, "value", "lo", "hi"]], keys)

    x = pd.read_csv(OUT / "crossed.csv")
    x = x[(x.passes > 0) & x.metric.isin(["train", "held", "gap"])].assign(setting=lambda q: q.share.map("{:g} of the days".format))
    keys = ["src", "model", "setting", "passes", "metric"]
    compare("crossed", d[d.study == "crossed"], x[[*keys, "value", "lo", "hi"]], keys)

    y = pd.read_csv(OUT / "library.csv")
    y = y[y.metric.isin(["train", "held", "gap"])].assign(setting=lambda q: q.spacing + " windows")
    compare("library", d[d.study == "library"], y[["setting", "metric", "value", "lo", "hi"]], ["setting", "metric"])

    e = pd.read_csv(PAPER / "domains/tables/estimates.csv", dtype={"stage": str})
    e = e[e.arm.isin(["fixed", "alternate"]) & ~e.stage.isin(["0", "later"]) & e.metric.isin(["train", "held", "gap_pp"])]
    e = e.assign(src=e.source, setting=e.stage, trained=e.arm.map(dict(fixed="early", alternate="both")), metric=e.metric.replace("gap_pp", "gap"))
    keys = ["src", "model", "trained", "setting", "metric"]
    compare("domains", d[d.study == "domains"], e[[*keys, "value", "lo", "hi"]], keys)

    q = pd.read_csv(PAPER / "tables/grid_fixed.csv")
    q = q[q.epoch > 0]
    name = dict(early="early", late="late", balanced="50% early", varied="varied", sampled="windows", all_leads="early, all leads")
    q = pd.concat([q.assign(metric=m, value=q[m], lo=q.get(f"{m}_lo", np.nan), hi=q.get(f"{m}_hi", np.nan)) for m in ("train", "held", "gap")])
    q = q.assign(trained=q.schedule.map(lambda p: name.get(p) or f"{p[3:]}% early"), passes=q.epoch.astype(float),
                 setting=q.rate.map("{:g}".format) + " " + q.decay)
    keys = ["src", "model", "trained", "setting", "passes", "metric"]
    compare("grid", d[d.study == "grid"], q[[*keys, "value", "lo", "hi"]], keys)


if __name__ == "__main__":
    main()
