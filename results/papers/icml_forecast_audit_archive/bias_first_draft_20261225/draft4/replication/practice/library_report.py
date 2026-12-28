"""Results of the library examples (PROTOCOL.md, parts H, M and N): searches, validation losses and errors at both origins.

    python library_report.py          # aggregates only

NHITS on load, the example of the paper: tables/library.csv, library_searches.csv and library_validation.csv. Every network and
dataset: tables/library_grid.csv, library_grid_searches.csv, library_grid_validation.csv and library_grid_predictions.csv, and with one
search left out at a time library_grid_omitted.csv (not planned).
"""

import json

import library_example as L
import numpy as np
import pandas as pd
from report import TABLES, band, cut, draws

SPACINGS = {24: "daily", 1: "hourly"}
SCORED = {"own": "library", "every": "every_hour", "midnight": "midnight"}
KEEP = ["step_size", "input_size", "learning_rate", "max_steps", "windows_batch_size", "scaler_type"]


def files(where, seed, spacing):
    """The losses of a cross-fit lie in one file, or in one file for each group of days."""
    whole = where / f"fit_{seed}_{spacing}.csv"
    return [whole] if whole.exists() else [where / f"fit_{seed}_{spacing}_{fold}.csv" for fold in range(L.FOLDS)]


def load(where, seed, spacing, series):
    """Per series and day: in-sample errors at midnight and noon (mean over the fits trained on the day) and held-out
    errors, for days with both. Then the errors on later days, averaged over the five fits."""
    d = pd.concat([pd.read_csv(p) for p in files(where, seed, spacing)])
    assert not d.duplicated(["part", "fold", "zone", "day"]).any() and d.fold.nunique() == L.FOLDS and d.zone.nunique() == series
    m = d.groupby(["part", "zone", "day"])[["early", "late"]].agg(["mean", "size"])
    size = m["early", "size"]
    assert size.loc["out"].eq(1).all() and size.loc["in"].le(L.FOLDS - 1).all() and size.loc["later"].eq(L.FOLDS).all()
    m = m.xs("mean", axis=1, level=1)
    both = m.loc["in"].join(m.loc["out"], lsuffix="_in", rsuffix="_out", how="inner")
    assert len(both) > 0.95 * series * (L.YEAR - L.HISTORY)
    return both, m.loc["later"]


def parts(frames):
    return [(q.to_numpy(), *(q.index.get_level_values(k).to_numpy() for k in ("zone", "day"))) for q in frames]


def passes(seed, config, series=8):
    """How often a cross-fit uses each of its training windows, with windows a day and an hour apart (mean over folds)."""
    _, group = L.blocks(seed)
    n = np.zeros(2)
    for fold in range(L.FOLDS):
        days = [b - a - config["input_size"] // 24 for a, b in L.runs(L.split(group, fold)[0]) if b - a > L.HISTORY]
        n += series * np.array([sum(days), sum(24 * m - 23 for m in days)]) / L.FOLDS
    return config["max_steps"] * config["windows_batch_size"] / n


def validation(where):
    """Losses of every chosen configuration with both spacings on the 28 validation days."""
    found = [json.loads(p.read_text()) for p in where.glob("validate_*.json")]
    return pd.DataFrame([(v["seed"], name, spacing, v[str(k)][key]) for v in sorted(found, key=lambda v: v["seed"])
                         for k, spacing in SPACINGS.items() for key, name in SCORED.items()], columns=["seed", "scored", "spacing", "loss"])


def summary(network="NHITS", data="load"):
    """Estimates with intervals, one row per search, and paired estimates on later days (not planned). A search whose cross-fit
    has a loss that is not finite stays in the table of searches and out of the estimates."""
    where, series = L.folder(network, data), len(L.PANELS[data][1])
    found = {s: json.loads((where / f"search_{s}.json").read_text()) for s in sorted(int(p.stem.split("_")[1]) for p in where.glob("search_*.json"))}
    fits = {s: {k: load(where, s, k, series) for k in SPACINGS} for s in found if all(p.exists() for k in SPACINGS for p in files(where, s, k))}
    seeds = [s for s, q in fits.items() if all(np.isfinite(f.to_numpy()).all() for pair in q.values() for f in pair)]
    if not seeds:
        return None
    table = pd.DataFrame([{"seed": s, "daily_tried": sum(t["step_size"] == 24 for t in f["trials"]), **{k: f["trials"][f["best"]][k] for k in KEEP},
                           "whole_year_midnight": f["insample_whole"][0], "whole_year_noon": f["insample_whole"][1]} for s, f in found.items()], index=list(found))
    table["passes_daily"], table["passes_hourly"] = np.array([passes(s, f["trials"][f["best"]], series) for s, f in found.items()]).T
    rows, n, held, later, days, frames, bias = [], len(seeds), {}, {}, {}, {}, {}
    for spacing, name in SPACINGS.items():
        q = [fits[s][spacing] for s in seeds]
        z = draws(parts([f[0] for f in q]))
        t, h = cut(z[:, 0], z[:, 1]), cut(z[:, 2], z[:, 3])
        a, b = z[:, 2] - z[:, 0], z[:, 3] - z[:, 1]
        held[name], days[name], frames[name] = z[:, 2:], [f[0].index for f in q], [f[0] for f in q]
        y = later[name] = draws(parts([f[1] for f in q]))
        for metric, v in dict(train=t, held=h, gap=h - t, early_in=z[:, 0], late_in=z[:, 1], early_out=z[:, 2], late_out=z[:, 3],
                              R_early=a, R_late=b, relative=100 * (a - b) / z[:, 2], early_later=y[:, 0], late_later=y[:, 1],
                              later=cut(y[:, 0], y[:, 1])).items():
            rows.append([name, metric, n, *band(v, n)])
        for column, v in dict(gap=h - t, held=h, early_out=z[:, 2], late_out=z[:, 3], bias=100 * (a - b) / z[:, 2]).items():
            if column in ("late_out", "bias"):  # in the table of all combinations only
                bias[f"{column}_{name}"] = pd.Series(v[1 : 1 + n], seeds)
            else:
                table.loc[seeds, f"{column}_{name}"] = v[1 : 1 + n]
            if column == "gap":
                table.loc[seeds, f"in_{name}"] = t[1 : 1 + n]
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
        table.loc[seeds, metric.replace("early_out", "hourly_saves")] = cut(a, b)
    columns = ["spacing", "metric", "searches", "value", "lo", "hi", "min_run", "max_run"]
    extra = [["hourly_instead", m, n, *band(cut(later["daily"][:, k], later["hourly"][:, k]), n)] for k, m in enumerate(("early_later", "late_later"))]
    return pd.DataFrame(rows, columns=columns), table, pd.DataFrame(extra, columns=columns), table.assign(**bias)


def omitted(network, data):
    """Not planned: the estimates behind N3 and N4 with each search left out in turn. Searches with a loss that is not finite are left out always."""
    where, series = L.folder(network, data), len(L.PANELS[data][1])
    seeds = [s for s in range(1, 11) if all(p.exists() for k in SPACINGS for p in files(where, s, k))]
    fits = {s: [load(where, s, k, series)[0] for k in SPACINGS] for s in seeds}
    seeds, rows = [s for s in seeds if all(np.isfinite(f.to_numpy()).all() for f in fits[s])], []
    for left in seeds if len(seeds) > 1 else ():
        day, hour = (draws(parts([fits[s][k] for s in seeds if s != left])) for k in range(2))
        biases = [100 * (z[:, 2] - z[:, 0] - z[:, 3] + z[:, 1]) / z[:, 2] for z in (day, hour)]
        for key, v in ((("hourly_instead", "late_out"), cut(day[:, 3], hour[:, 3])), (("daily", "relative"), biases[0]), (("hourly", "relative"), biases[1])):
            rows.append([left, *key, *band(v, len(seeds) - 1)[:3]])
    return pd.DataFrame(rows, columns=["left_out", "spacing", "metric", "value", "lo", "hi"])


def predictions(d, table, scored):
    """N1 to N4 for one network and dataset, with the counts behind the first two."""
    value = d.set_index(["spacing", "metric"])
    every = scored[scored.scored.eq("every_hour")].pivot(index="seed", columns="spacing", values="loss")
    night = scored[scored.scored.eq("midnight")].pivot(index="seed", columns="spacing", values="loss")
    daily, wins = int(table.step_size.eq(24).sum()), int((every.hourly < every.daily).sum())
    b = value.loc[[("daily", "relative"), ("hourly", "relative")]]
    return dict(searches=len(table), daily_chosen=daily, validated=len(every), hourly_wins_every_hour=wins,
                hourly_wins_midnight=int((night.hourly < night.daily).sum()), fitted=int(d.searches.max()), N1=daily >= 8, N2=wins >= 8,
                N3=bool(value.lo["hourly_instead", "late_out"] > 0), N4=bool(b.lo.iloc[0] > 0 and abs(b.value.iloc[1]) < abs(b.value.iloc[0]) / 2))


def main():
    TABLES.mkdir(parents=True, exist_ok=True)

    def save(d, name):
        d.to_csv(TABLES / f"library{name}.csv", index=False, float_format="%.6g")

    grid = {k: [] for k in ("", "_searches", "_validation", "_predictions", "_omitted")}
    for data in L.PANELS:
        for network in L.NETWORKS:
            if (found := summary(network, data)) is None:
                continue
            d, table, extra, with_bias = found
            scored = validation(L.folder(network, data))
            if (network, data) == ("NHITS", "load"):
                for q, name in ((d, ""), (table, "_searches"), (scored, "_validation")):
                    save(q, name)
            key = dict(network=network, data=data)
            for name, q in (("", pd.concat([d, extra])), ("_searches", with_bias), ("_validation", scored),
                            ("_predictions", pd.DataFrame([predictions(d, table, scored)]) if len(scored) else pd.DataFrame()),
                            ("_omitted", omitted(network, data))):
                if len(q):
                    grid[name].append(q.assign(**key)[[*key, *q.columns]])
    for name, q in grid.items():
        if q:
            save(pd.concat(q), "_grid" + name)
    d = pd.concat(grid[""]).set_index(["network", "data", "spacing", "metric"])[["value", "lo", "hi"]].round(1)
    show = [("daily", "relative"), ("hourly", "relative"), ("hourly_instead", "early_out"), ("hourly_instead", "late_out"), ("daily", "train"), ("daily", "held")]
    print(d[d.index.droplevel([0, 1]).isin(show)].to_string())
    if grid["_predictions"]:
        print(pd.concat(grid["_predictions"]).to_string(index=False))


if __name__ == "__main__":
    main()
