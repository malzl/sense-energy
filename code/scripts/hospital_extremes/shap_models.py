"""SHAP values for the forecasting models of the common comparison (test period, all seven lead days, median forecast).

    python shap_models.py predictors lightgbm|regression temperature|rich     one value for each predictor
    python shap_models.py inputs MODEL [--part i/n] [--every 4]               one value for each of five weather inputs, any model
    python shap_models.py collect                                             writes shap/inputs.csv

predictors: exact for the fitted model. LightGBM: TreeSHAP (reference = the training rows on the paths of the trees). Regression: coefficient x
(value - training mean). Both are exact sums: reference + contributions = median forecast. Unit: % of the mean demand of the site.
inputs: the same definition for every model. Each weather input is either the issued forecast or typical weather (mean of all day-ahead forecasts of
the month, site and hour). All 32 combinations are run, so the Shapley values are exact and add up to the difference between the forecast
with issued weather and the forecast with typical weather. Meter readings and the calendar always stay. Chronos models need a GPU.
SHAP explains the model. It is not the effect of an intervention and not the effect of the weather itself.
"""

import argparse
import itertools
import math
import time

import numpy as np
import pandas as pd
import run_rich
from run_rich import FIELDS, HOURS
from scenario_base import HOME, RAM, ROOT, four, panel

import sys  # isort: skip

sys.path[:0] = [
    str(ROOT / "code/scripts" / d) for d in ("hospital_hierarchy", "hospital_transformer")
]
OUT, KEEP = HOME / "shap", RAM / "shap"
WHERE = ["acute without CHP", "acute with CHP", "other inpatient", "other clinical"]
SHORT = {
    "temp": "temperature",
    "sun_mean": "irradiance",
    "humidity_mean": "humidity",
    "wind_mean": "wind",
    "rain_mean": "rain",
}


def family(name):
    """Groups of the predictors, as in the supplement."""
    if name in ("slot", "weekday", "season", "lead"):
        return "time, weekday and lead time"
    if name in ("holiday", "previous", "distance"):
        return "bank holidays"
    if name.startswith(("temp", "hdd", "cdd", "anomaly", "normal")) or name.startswith("degrees"):
        return "temperature"
    if name.startswith(("sun", "humidity", "wind", "rain")):
        return name.split("_")[0].split(" ")[0].replace("sun", "irradiance")
    return "meter readings"


def rows(a, n, seed=5):
    """Random half-hours of the test period: issue, site and lead time with equal weight."""
    rng = np.random.default_rng(seed)
    i, j, h = (
        rng.integers(len(a["anchors"]), size=n),
        rng.integers(77, size=n),
        rng.integers(HOURS, size=n),
    )
    u = a["anchors"][i]
    t = u + h
    ok = (t < a["split"][-1]) & a["ok"][u, j]
    ok[ok] &= np.isfinite(a["y"][t[ok], j[ok]]) & (a["clock"][u[ok] - 1] == a["clock"][t[ok]])
    return i[ok], u[ok], j[ok], t[ok]


def predictors(model, inputs, n=240000):
    from models import Fit, dataset, design

    arm = {"temperature": "control", "rich": "rich"}[inputs]
    a = dataset(long=True)
    i, u, j, t = rows(a, n)
    if model == "lightgbm":
        from fitted_nodes import rich_design

        rich_design()
        fit = Fit(a, arm, deadline=None)
        d = design(a, u, j, t, arm, 0)
        names, x = list(d), np.column_stack(list(d.values())).astype("f")
        booster = fit.fits[0]
        c = booster.predict(x, pred_contrib=True, num_threads=3)
        point, c, base = booster.predict(x, num_threads=3), c[:, :-1], c[:, -1]
    else:
        from rich_regression import MORE, RichRegression
        from temperature_regression import KNOTS, Regression

        fit = (RichRegression if inputs == "rich" else Regression)(a)
        x = fit.features(u, j, t)
        names = list(design(a, u[:5], j[:5], t[:5], "calendar", 0))
        names += [
            f"degrees {'above' if s > 0 else 'below'} {k}, part {p}"
            for s, k in KNOTS
            for p in range(4)
        ]
        if inputs == "rich":
            names += [f"{k}, part {p}" for k in MORE for p in range(4)] + [
                f"wind in cold, part {p}" for p in range(4)
            ]
        assert len(names) == x.shape[1]
        c, base, point = np.empty(x.shape), np.empty(len(x)), np.empty(len(x))
        for s in range(77):
            k = j == s
            scale, lasso = fit.fits[s][0], fit.fits[s][1]
            c[k] = (x[k] - scale.mean_) / scale.scale_ * lasso.coef_
            base[k], point[k] = lasso.intercept_, fit.fits[s].predict(x[k])
    gap = np.abs(base + c.sum(1) - point).max()
    print(
        model,
        inputs,
        "rows",
        len(x),
        "predictors",
        len(names),
        "largest difference between the sum and the forecast",
        gap,
        flush=True,
    )
    assert gap < 1e-3
    unit = 100 * (a["week"][u, j] / a["scale"][j])[:, None]
    # The error quantiles add a constant shift for each block of lead time. It does not depend on a predictor.
    c = c * unit
    day, T = (t - u) // 48, a["w"]["temp"]
    step = a["utcslot"][t] - 48 * a["run"][u]
    temp = T[a["run"][u], j, np.minimum((step + 6) // 12, T.shape[2] - 1)]
    tr, te = a["split"][0], a["split"][1]
    r = np.unique(a["run"][tr:te])
    lo, hi = np.nanpercentile(T[r][:, :, 4:8].mean(-1), [5, 95], axis=0)
    hol, wk = a["holiday"][t] > 0, a["weekday"][t] >= 5
    g = four(a)[j]
    masks = (
        {"all": np.ones(len(x), bool)}
        | {w: g == k for k, w in enumerate(WHERE)}
        | {f"day {k + 1}": day == k for k in range(7)}
    )
    masks |= {
        "weekday": ~wk & ~hol,
        "weekend": wk & ~hol,
        "bank holiday": hol,
        "cold": temp < lo[j],
        "moderate": (temp >= lo[j]) & (temp <= hi[j]),
        "hot": temp > hi[j],
    }
    group = np.array([family(v) for v in names])
    kinds = list(dict.fromkeys(group))
    sums = np.stack([c[:, group == k].sum(1) for k in kinds], 1)
    w = np.random.default_rng(3).exponential(size=(1000, i.max() // 14 + 1))
    out = []
    for label, m in masks.items():
        for names_, v, level in ((names, c, "predictor"), (kinds, sums, "group")):
            b = i[m] // 14
            cells = np.stack(
                [np.bincount(b, np.abs(v[m, k]), w.shape[1]) for k in range(v.shape[1])], 1
            )
            count = np.bincount(b, minlength=w.shape[1])
            q = np.percentile((w @ cells) / (w @ count)[:, None], [2.5, 97.5], axis=0)
            for k, name in enumerate(names_):
                out.append(
                    (
                        model,
                        inputs,
                        level,
                        name,
                        family(name) if level == "predictor" else name,
                        label,
                        np.abs(v[m, k]).mean(),
                        q[0, k],
                        q[1, k],
                        v[m, k].mean(),
                        int(m.sum()),
                    )
                )
    f = pd.DataFrame(
        out,
        columns=[
            "model",
            "inputs",
            "level",
            "name",
            "family",
            "where",
            "mean_abs",
            "lo",
            "hi",
            "mean",
            "rows",
        ],
    )
    f.to_csv(OUT / f"predictors_{model}_{inputs}.csv", index=False)
    print(f[f["where"].eq("all") & f.level.eq("group")].round(2).to_string())
    print(
        f[f["where"].eq("all") & f.level.eq("predictor")]
        .sort_values("mean_abs", ascending=False)
        .head(12)[["name", "mean_abs", "mean"]]
        .round(2)
        .to_string()
    )
    # Values for the scatter panels: aggregates only leave the machine, so this file is private.
    KEEP.mkdir(exist_ok=True, mode=0o700)
    pick = np.random.default_rng(1).choice(len(x), 20000, replace=False)
    np.savez(
        KEEP / f"rows_{model}_{inputs}.npz",
        names=names,
        x=x[pick],
        c=c[pick].astype("f"),
        temp=temp[pick],
        group=g[pick],
        slot=a["slot"][t][pick],
    )


def typical():
    """Issued weather and typical weather in the layout [run, site, step]."""
    from weather_inputs import months

    a, W = panel(), run_rich.weather("issued")
    mon = months(a, W["temp"].shape)
    first, out = mon[:, 5], {}
    for k in FIELDS:
        day = W[k][:, :, 4:8].astype(float)
        mean = np.stack([np.nanmean(day[first == m], 0) for m in range(1, 13)])
        z = np.empty_like(W[k])
        for s in range(z.shape[2]):
            z[:, :, s] = mean[mon[:, s] - 1, :, s % 4]
        out[k] = z
    return W, out


def inputs(model, part, every):
    if model in ("chronos2", "base", "large"):
        make = run_rich.chronos
    else:
        make = {
            "lightgbm": run_rich.lightgbm,
            "regression": run_rich.regression,
            "timexer": run_rich.timexer,
        }[model]
    KEEP.mkdir(exist_ok=True, mode=0o700)
    f = KEEP / f"typical_{part[0]}_{model}.npz"  # each process builds its own copy
    W, N = typical()
    a, levels, forecast = make(model)
    mid = int(np.argmin(np.abs(np.asarray(levels) - 0.5)))
    sets = [c for r in range(6) for c in itertools.combinations(range(5), r)]
    weight = {s: math.factorial(s) * math.factorial(4 - s) / math.factorial(5) for s in range(5)}
    mixed = {c: {k: (W if q in c else N)[k] for q, k in enumerate(FIELDS)} for c in sets}
    folder = KEEP / f"inputs_{model}"
    folder.mkdir(exist_ok=True, mode=0o700)
    tic, todo = time.time(), a["anchors"][::every][part[0] :: part[1]]
    for n, b in enumerate(todo):
        f = folder / f"{b}.npz"
        if f.exists():
            continue
        v = {}
        for c in sets:
            q = np.asarray(forecast(int(b), mixed[c])[0][:, :, mid], float).reshape(77, 7, 48) * 100
            v[c] = np.stack([q.mean(-1), q.max(-1)], -1)
        phi = np.zeros((5, 77, 7, 2))
        for k in range(5):
            for c in sets:
                if k not in c:
                    phi[k] += weight[len(c)] * (v[tuple(sorted((*c, k)))] - v[c])
        assert np.nanmax(np.abs(phi.sum(0) - (v[sets[-1]] - v[()]))) < 1e-6
        np.savez(f, phi=phi.astype("f"), typical=v[()].astype("f"), issued=v[sets[-1]].astype("f"))
        if n in (0, 4) or n == len(todo) - 1:
            print(
                time.strftime("%H:%M:%S"),
                model,
                part,
                n + 1,
                len(todo),
                round(time.time() - tic),
                "s",
                flush=True,
            )


def collect():
    from response import windows

    a = panel()
    g, mon, out = four(a), a["month"], []
    T = windows(a, run_rich.weather("issued")["temp"])
    order = T.reshape(-1, 77, 7)
    lo, hi = np.nanpercentile(order, [5, 95], axis=(0, 2))
    for folder in sorted(KEEP.glob("inputs_*")):
        model = folder.name.split("_", 1)[1]
        have = [(i, b) for i, b in enumerate(a["anchors"]) if (folder / f"{b}.npz").exists()]
        if not have:
            continue
        phi = np.stack(
            [np.load(folder / f"{b}.npz")["phi"] for _, b in have]
        )  # issue, input, site, day, (mean, peak)
        i = np.array([k for k, _ in have])
        t = T[i][:, None, :, :]
        w = np.random.default_rng(3).exponential(size=(1000, 29))
        month = np.array([mon[b] for _, b in have])
        for m, what in enumerate(("daily mean", "daily peak")):
            v = phi[..., m]
            wheres = {
                "all": np.ones_like(t, bool),
                "hottest 5%": t > hi[None, None, :, None],
                "coldest 5%": t < lo[None, None, :, None],
                "summer": np.broadcast_to(np.isin(month, (6, 7, 8))[:, None, None, None], t.shape),
                "winter": np.broadcast_to(np.isin(month, (12, 1, 2))[:, None, None, None], t.shape),
            }
            for wh, keep in wheres.items():
                for gn, gm in [
                    ("all sites", np.ones(77, bool)),
                    ("without acute CHP", g != 1),
                    *((x, g == k) for k, x in enumerate(WHERE)),
                ]:
                    k = keep & gm[None, None, :, None] & np.isfinite(v[:, :1])
                    n = np.bincount(i // 14, k.sum((1, 2, 3)), 29)
                    for q, name in enumerate(FIELDS):
                        for stat, z in (("mean absolute", np.abs(v[:, q])), ("mean", v[:, q])):
                            s = np.bincount(
                                i // 14, np.where(k[:, 0], np.nan_to_num(z), 0).sum((1, 2)), 29
                            )
                            r = (w @ s) / np.maximum(w @ n, 1e-9)
                            days = len(np.unique((i // 14)[k.any((1, 2, 3))]))
                            ci = np.percentile(r, [2.5, 97.5]) if days >= 4 else (np.nan, np.nan)
                            out.append(
                                (
                                    model,
                                    what,
                                    wh,
                                    gn,
                                    SHORT[name],
                                    stat,
                                    s.sum() / max(n.sum(), 1),
                                    *ci,
                                    len(have),
                                )
                            )
    f = pd.DataFrame(
        out,
        columns=[
            "model",
            "outcome",
            "days",
            "sites",
            "input",
            "statistic",
            "value",
            "lo",
            "hi",
            "issues",
        ],
    )
    f.to_csv(OUT / "inputs.csv", index=False)
    p = f[f.outcome.eq("daily mean") & f.sites.eq("without acute CHP")]
    print(
        p.pivot_table(index=["days", "statistic", "model"], columns="input", values="value")[
            list(SHORT.values())
        ]
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    q.add_argument("task")
    q.add_argument("names", nargs="*")
    q.add_argument("--part", default="0/1")
    q.add_argument("--every", type=int, default=4)
    z = q.parse_args()
    OUT.mkdir(exist_ok=True)
    if z.task == "predictors":
        predictors(*z.names)
    elif z.task == "inputs":
        inputs(z.names[0], tuple(int(v) for v in z.part.split("/")), z.every)
    else:
        collect()
