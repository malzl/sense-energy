"""Forecast peak time as a distribution over 48 local half-hours.

Score against a uniformly selected tied maximum with exact expected CRPS.
"""

import numpy as np
import pandas as pd
from high_peaks import OUT, V2, A, crps13, panel

# isort: split
# Load the study helpers after high_peaks registers their directories.
from _paths import TAU, interpolate

GRID = (np.arange(28) + 0.5) / 28
MODELS = {
    "meter": "large_c32768_none",
    "calendar": "large_c32768_flag",
    "seasonal temperature": "large_c32768_tempclim",
    "issued temperature": "large_c32768_temp",
    "refitted tree": "lgb_long_temp_refit",
}


def timing(x):
    share = x == x.max(axis=1, keepdims=True)
    return share / share.sum(axis=1, keepdims=True)


def score(p, y):
    # For tied observed peaks, E[(F-I)^2] = F^2 - 2*F*G + G at each cut.
    f = p.cumsum(1)[:, :-1]
    g = y.cumsum(1)[:, :-1]
    return 0.5 * np.sum(f * f - 2 * f * g + g, 1)


def build(early=False):
    if early:
        test = pd.read_parquet(V2 / "inputs/confirm.parquet")
        test["d"] = test["first"] // 48
        test["slotday"] = (test.day - pd.Timestamp("2024-06-01")).dt.days
        test = test[test.slotday < 364]
        sub = test.loc[np.load(A / "dependence/earlier_peak_forecasts.npz")["case"]]
    else:
        _, test, sub = panel()
    name = "confirm_d01" if early else "d01"
    weather_name = "confirm" if early else "test"
    suffix = "_earlier" if early else ""
    a = np.load(V2 / "panel.npz")
    r = pd.read_csv(V2 / "roster.csv").sort_values("j")
    y = a["y"].astype(float).reshape(-1, 48, 77).transpose(0, 2, 1)
    valid = np.isfinite(y).all(2) & ~a["clock_change"][::48, None].astype(bool)
    date = pd.DatetimeIndex(a["day"][::48])
    scale = r.scale_kwh.to_numpy()
    if early:
        scale = np.nanmean(y[date < "2024-05-31"], axis=(0, 2))
    truth = timing(y[sub.d, sub.j])
    data = {name: np.zeros_like(truth) for name in ["same weekday", "recent days"] + list(MODELS)}
    models = {
        k: np.load(V2 / "forecasts" / name / (v + ".npy"), mmap_mode="r")
        for k, v in MODELS.items()
        if not early or k in ("calendar", "seasonal temperature", "issued temperature")
    }
    data = {k: v for k, v in data.items() if k not in MODELS or k in models}
    size = {k: np.zeros((len(sub), 13)) for k in models}
    hybrid = "temperature with calendar ranks"
    size[hybrid] = np.zeros((len(sub), 13))
    data[hybrid] = np.zeros_like(truth)
    for j in range(77):
        g = test[test.j.eq(j) & ~test.clock_change & test.observed.eq(48)].sort_values("d")
        d = g.d.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= 28)
        donors = end[t, None] + np.arange(-28, 0)
        ix = sub.index.get_indexer(g.index[t])
        assert (ix >= 0).all() and (d[donors] <= d[t, None] - 2).all()
        data["recent days"][ix] = timing(y[d[donors], j].transpose(0, 2, 1)).mean(2)
        for dow in range(7):
            past = np.flatnonzero(valid[:, j] & (date.dayofweek == dow))
            chosen = np.where(date.dayofweek[d[t]] == dow)[0]
            cut = np.searchsorted(past, d[t[chosen]] - 2, side="right")
            assert (cut >= 4).all()
            hist = past[cut[:, None] + np.arange(-4, 0)]
            assert (hist <= d[t[chosen], None] - 2).all()
            data["same weekday"][ix[chosen]] = timing(y[hist, j].transpose(0, 2, 1)).mean(2)
        for key, m in models.items():
            q = np.maximum(m[g.index].astype(float), 0)
            err = (y[d, j] - q[..., 6]) / np.maximum(0.01 * scale[j], q[..., 11] - q[..., 1])
            rank = err[donors].transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)
            if key == "calendar":
                fixed = rank
            if key == "issued temperature":
                combined = np.take_along_axis(interpolate(GRID, TAU, q[t]), fixed, axis=-1)
                data[hybrid][ix] = timing(combined).mean(2)
                size[hybrid][ix] = interpolate(TAU, GRID, np.sort(combined.max(axis=1), axis=1))
            paths = np.take_along_axis(interpolate(GRID, TAU, q[t]), rank, axis=-1)
            data[key][ix] = timing(paths).mean(2)
            size[key][ix] = interpolate(TAU, GRID, np.sort(paths.max(axis=1), axis=1))
    if not early:
        prev = np.load(A / "direct/reconstruction.npz")
        np.testing.assert_array_equal(prev["case_index"], sub.index)
        for key, ref in [
            ("issued temperature", "historical"),
            ("meter", "historical_meter"),
            ("refitted tree", "historical_refit"),
        ]:
            np.testing.assert_allclose(size[key], prev[ref], atol=1.0e-6)
    for p in data.values():
        np.testing.assert_allclose(p.sum(1), 1)
    site = sub.j.to_numpy()
    day = sub.slotday.to_numpy()
    with np.load(V2 / f"inputs/temperature_{weather_name}_d01.npz") as f:
        weather = f["past"].reshape(-1, 48, 77).astype(float)
    hist = (
        (date >= "2023-06")
        & (date < ("2024-06" if early else "2025-06"))
        & ~a["clock_change"][::48].astype(bool)
    )
    masks = {"all": np.ones(len(day), bool)}
    for nm, sl, q in [
        ("cold morning", slice(16, 24), 0.1),
        ("hot afternoon", slice(24, 36), 0.9),
        ("cold day", slice(None), 0.1),
        ("hot day", slice(None), 0.9),
    ]:
        T = weather[:, sl].mean(axis=1)
        cut = np.quantile(T[hist], q, axis=0)[site]
        masks[nm] = T[sub.d, site] < cut if q < 0.5 else T[sub.d, site] > cut
    masks["moderate day"] = ~(masks["hot day"] | masks["cold day"])
    ypk = y[sub.d, site].max(1)
    metrics = {}
    for k, p in data.items():
        metrics[k] = {
            "time_crps_h": score(p, truth),
            "morning_pct": 100 * p[:, 16:24].sum(1),
            "afternoon_pct": 100 * p[:, 24:36].sum(1),
        }
        if k in size:
            peak = size[k]
            metrics[k].update(
                crps=100 * crps13(ypk, peak) / scale[site],
                coverage_pct=100.0 * ((ypk >= peak[:, 1]) & (ypk <= peak[:, -2])),
            )
    metrics["observed"] = dict(
        morning_pct=100 * truth[:, 16:24].sum(1), afternoon_pct=100 * truth[:, 24:36].sum(1)
    )
    block = day // 14
    nb = int(block.max()) + 1
    w = np.random.default_rng(413).exponential(size=(3999, nb))
    result = []
    contrasts = []
    for group, sites in [("all", np.ones(77, bool)), ("acute", r.acute.to_numpy())]:
        for nm, select in masks.items():
            take = sites[site] & select
            ids, idx = np.unique(site[take], return_inverse=True)
            index = block[take] * len(ids) + idx

            def table(v, index=index, take=take, ids=ids):
                return np.bincount(index, weights=v[take], minlength=nb * len(ids)).reshape(nb, -1)

            denom = table(np.ones(len(site)))
            attrs = dict(
                group=group,
                weather=nm,
                n=take.sum(),
                sites=len(ids),
                days=len(np.unique(day[take])),
            )
            for model, values in metrics.items():
                result.append(
                    dict(
                        **attrs,
                        model=model,
                        **{k: (table(v).sum(0) / denom.sum(0)).mean() for k, v in values.items()},
                    )
                )
            for base in (
                "same weekday",
                "recent days",
                "meter",
                "calendar",
                "seasonal temperature",
                "refitted tree",
                "observed",
                hybrid,
            ):
                for key in ("time_crps_h", "crps", "afternoon_pct", "morning_pct"):
                    if base not in metrics or key not in metrics[base]:
                        continue
                    if key.endswith("pct") and base != "observed":
                        continue
                    tab = table(metrics["issued temperature"][key] - metrics[base][key])
                    z = tab.sum(0) / denom.sum(0)
                    lo, hi = np.quantile(((w @ tab) / (w @ denom)).mean(1), [0.025, 0.975])
                    # Drop one calendar block and one trust in turn.
                    omit = denom.sum(0) - denom
                    good = (omit > 0).all(1) & (denom.sum(1) > 0)
                    d = ((tab.sum(0) - tab[good]) / omit[good]).mean(1)
                    tr = pd.factorize(r.trust.to_numpy()[ids])[0]
                    lto = np.array([z[tr != k].mean() for k in np.unique(tr)])
                    # Independent exponential weights at the trust and date block levels.
                    wt = np.random.default_rng(1324).exponential(size=(len(w), tr.max() + 1))[:, tr]
                    joint = (((w @ tab) / (w @ denom)) * wt).sum(1) / wt.sum(1)
                    jl, jh = np.quantile(joint, [0.025, 0.975])
                    contrasts.append(
                        dict(
                            **attrs,
                            reference=base,
                            metric=key,
                            diff=z.mean(),
                            lo=lo,
                            joint_lo=jl,
                            joint_hi=jh,
                            blocks=np.sum(denom.sum(1) > 0),
                            omissions=len(d),
                            block_min=d.min(),
                            block_max=d.max(),
                            trust_min=lto.min(),
                            trust_max=lto.max(),
                            hi=hi,
                            lower=(z < 0).sum(),
                        )
                    )
    out = pd.DataFrame(result)
    out.to_csv(OUT / ("time_forecasts" + suffix + ".csv"), index=False)
    pairs = pd.DataFrame(contrasts)
    pairs.to_csv(OUT / ("time_pairs" + suffix + ".csv"), index=False)
    print(
        out.query("group=='acute' and weather in ['all','hot afternoon']")
        .round(3)
        .to_string(index=False)
    )
    print(
        pairs.query("reference=='calendar' and weather in ['all','cold morning','hot afternoon']")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    build(True)
    build()
