"""Results of the library example (PROTOCOL.md, part H): hypotheses H1 and H2, searches, and errors at both origins.

    python library_report.py          # writes tables/library.csv and tables/library_searches.csv, aggregates only
"""

import json
import re

import library_example as L
import numpy as np
import pandas as pd
from report import TABLES, band, cut, draws

SPACINGS = {24: "daily", 1: "hourly"}


def load(seed, spacing):
    """Per zone and day: in-sample errors at midnight and noon (mean over the fits trained on the day) and held-out
    errors, for days with both. Then the errors on later days, averaged over the five fits."""
    d = pd.read_csv(L.OUT / f"fit_{seed}_{spacing}.csv")
    assert not d.duplicated(["part", "fold", "zone", "day"]).any() and np.isfinite(d[["early", "late"]]).all().all()
    m = d.groupby(["part", "zone", "day"])[["early", "late"]].agg(["mean", "size"])
    size = m["early", "size"]
    assert size.loc["out"].eq(1).all() and size.loc["in"].le(L.FOLDS - 1).all() and size.loc["later"].eq(L.FOLDS).all()
    m = m.xs("mean", axis=1, level=1)
    both = m.loc["in"].join(m.loc["out"], lsuffix="_in", rsuffix="_out", how="inner")
    assert len(both) > 0.95 * 8 * (L.YEAR - L.HISTORY)
    return both, m.loc["later"]


def parts(frames):
    return [(q.to_numpy(), *(q.index.get_level_values(k).to_numpy() for k in ("zone", "day"))) for q in frames]


def passes(seed, config):
    """How often a cross-fit uses each of its training windows, with windows a day and an hour apart (mean over folds)."""
    _, group = L.blocks(seed)
    n = np.zeros(2)
    for fold in range(L.FOLDS):
        days = [b - a - config["input_size"] // 24 for a, b in L.runs(L.split(group, fold)[0]) if b - a > L.HISTORY]
        n += len(L.ZONES) * np.array([sum(days), sum(24 * m - 23 for m in days)]) / L.FOLDS
    return config["max_steps"] * config["windows_batch_size"] / n


def main():
    seeds = sorted(int(re.search(r"_(\d+)\.", p.name)[1]) for p in L.OUT.glob("search_*.json"))
    seeds = [s for s in seeds if all((L.OUT / f"fit_{s}_{k}.csv").exists() for k in SPACINGS)]
    found = {s: json.loads((L.OUT / f"search_{s}.json").read_text()) for s in seeds}
    keep = ["step_size", "input_size", "learning_rate", "max_steps", "windows_batch_size", "scaler_type"]
    table = pd.DataFrame([{"seed": s, "daily_tried": sum(t["step_size"] == 24 for t in f["trials"]),
                           **{k: f["trials"][f["best"]][k] for k in keep}, "whole_year_midnight": f["insample_whole"][0],
                           "whole_year_noon": f["insample_whole"][1]} for s, f in found.items()])
    rows, n, held, days, frames = [], len(seeds), {}, {}, {}
    own = (table.step_size == 24).to_numpy()
    table["passes_daily"], table["passes_hourly"] = np.array([passes(s, f["trials"][f["best"]]) for s, f in found.items()]).T
    for spacing, name in SPACINGS.items():
        data = [load(s, spacing) for s in seeds]
        z = draws(parts([q[0] for q in data]))
        t, h = cut(z[:, 0], z[:, 1]), cut(z[:, 2], z[:, 3])
        a, b = z[:, 2] - z[:, 0], z[:, 3] - z[:, 1]
        held[name], days[name], frames[name] = z[:, 2:], [q[0].index for q in data], [q[0] for q in data]
        y = draws(parts([q[1] for q in data]))
        for metric, v in dict(train=t, held=h, gap=h - t, early_in=z[:, 0], late_in=z[:, 1], early_out=z[:, 2], late_out=z[:, 3],
                              R_early=a, R_late=b, relative=100 * (a - b) / z[:, 2], early_later=y[:, 0], late_later=y[:, 1],
                              later=cut(y[:, 0], y[:, 1])).items():
            rows.append([name, metric, n, *band(v, n)])
        table[f"gap_{name}"] = (h - t)[1 : 1 + n]
        table[f"in_{name}"], table[f"held_{name}"] = t[1 : 1 + n], h[1 : 1 + n]
        table[f"early_out_{name}"] = z[1 : 1 + n, 2]
    # not planned: held-out error saved by hourly instead of daily windows, on the same days and folds (paired draws)
    assert all(a.equals(b) for a, b in zip(*days.values(), strict=True))
    for k, metric in enumerate(("early_out", "late_out")):
        rows.append(["hourly_instead", metric, n, *band(cut(held["daily"][:, k], held["hourly"][:, k]), n)])
    # not planned: the same for the midnight forecast, on the 28 days by which the search had chosen and on all others. The 28 days
    # hold two periods of 14 days, too few to resample, so these rows have no interval.
    chosen = days["daily"][0].get_level_values("day") >= L.YEAR - L.BLOCK
    night = {k: np.stack([f["early_out"].to_numpy() for f in v]) for k, v in frames.items()}  # searches x zones and days
    for metric, m in (("early_out_validation_days", chosen), ("early_out_other_days", ~chosen)):
        a, b = night["daily"][:, m].mean(1), night["hourly"][:, m].mean(1)
        rows.append(["hourly_instead", metric, n, cut(a.mean(), b.mean()), np.nan, np.nan, cut(a, b).min(), cut(a, b).max()])
        table[metric.replace("early_out", "hourly_saves")] = cut(a, b)
    d = pd.DataFrame(rows, columns=["spacing", "metric", "searches", "value", "lo", "hi", "min_run", "max_run"])
    TABLES.mkdir(parents=True, exist_ok=True)
    d.to_csv(TABLES / "library.csv", index=False, float_format="%.6g")
    table.to_csv(TABLES / "library_searches.csv", index=False, float_format="%.6g")
    g = d[d.metric == "gap"].set_index("spacing")
    print(d.round(2).to_string(index=False))
    print(table.round(2).to_string(index=False))
    print({"searches": n, "daily chosen": int(own.sum()), "H1": bool(g.lo["daily"] > 0),
           "H2": bool(abs(g.value["hourly"]) < abs(g.value["daily"]) / 2)})


if __name__ == "__main__":
    main()
