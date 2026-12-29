"""Can a forecast be the baseline for the effect of a cause? (protocol: scenarios/INTERVENTIONS.md, part A)

python intervention_baseline.py weather     slope of the forecast error on the unexpected heat and cold -> interventions/baseline_weather.csv
python intervention_baseline.py steps       how fast the forecast absorbs a lasting change              -> interventions/baseline_steps.csv
"""

import sys

import numpy as np
import pandas as pd
from response import CACHE, frame, observed
from scenario_base import HALF, HOME, PRIVATE, era5, four, panel
from sklearn.ensemble import HistGradientBoostingRegressor

OUT = HOME / "interventions"
DRAWS = 1000
DOSES = {"heat": lambda t: np.maximum(t - 16, 0), "cold": lambda t: np.maximum(12 - t, 0)}


def errors(a, key):
    """Measured minus median forecast by issue, site and lead day, % of the mean demand of the site."""
    out = np.full((len(a["anchors"]), 77, 7), np.nan, "f")
    for i, b in enumerate(a["anchors"]):
        with np.load(CACHE / key / str(b) / "00.npz") as z:
            out[i] = -100 * z["residual"].reshape(77, 7, 48).mean(-1)
    return out


def daily_windows(a, back=0):
    """Mean realised temperature of the seven windows and of the days before each issue; back = days earlier."""
    t, _, start = era5(a)
    c = np.vstack([np.zeros((1, 77)), np.cumsum(np.nan_to_num(t.astype(float)), 0)])
    at = ((a["wall"][a["anchors"]] - start) // (2 * HALF)).astype(int) - 24 * back
    mean = lambda lo, hi: (c[at + hi] - c[at + lo]) / (hi - lo)  # noqa: E731
    ahead = np.stack([mean(24 * k, 24 * k + 24) for k in range(7)], -1)
    past = np.stack([mean(-24, 0), mean(-72, -24), mean(-168, -72)], -1)
    return ahead, past


def expected(a, name, ahead, past):
    """Dose expected from what was known at the time of issue; learned from the days before the test period."""
    t, _, start = era5(a)
    c = np.vstack([np.zeros((1, 77)), np.cumsum(np.nan_to_num(t.astype(float)), 0)])
    first = int((a["wall"][a["anchors"][0]] - start) // (2 * HALF))
    at = np.arange(first - 24 * 8, 168, -24)[::-1]
    mean = lambda lo, hi: (c[at + hi] - c[at + lo]) / (hi - lo)  # noqa: E731
    hour0 = pd.Timestamp(start, tz="UTC")
    season = lambda i: 2 * np.pi * ((hour0 + pd.to_timedelta(i, "h")).dayofyear.to_numpy() / 365.25)  # noqa: E731
    X = np.stack([mean(-24, 0), mean(-72, -24), mean(-168, -72)], -1)
    s = season(at)
    X = np.concatenate([X, np.stack([np.sin(s), np.cos(s)], -1)[:, None].repeat(77, 1)], -1)
    now = ((a["wall"][a["anchors"]] - start) // (2 * HALF)).astype(int)
    s = season(now)
    Z = np.concatenate([past, np.stack([np.sin(s), np.cos(s)], -1)[:, None].repeat(77, 1)], -1)
    out = np.empty_like(ahead)
    for k in range(7):
        m = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, min_samples_leaf=200)
        m.fit(X.reshape(-1, 5), DOSES[name](mean(24 * k, 24 * k + 24)).ravel())
        out[..., k] = m.predict(Z.reshape(-1, 5)).reshape(ahead.shape[:2])
    return out


def within(v, code):
    """Deviation from the mean of the cell."""
    n = np.bincount(code)
    return v - (np.bincount(code, v) / np.maximum(n, 1))[code]


def slopes(y, D, site, block, w):
    """Slopes of y on the columns of D for each site: [draw, site, column]."""
    p, nb = D.shape[1], w.shape[1]
    cell = site * nb + block
    xx = np.stack(
        [[np.bincount(cell, D[:, i] * D[:, j], 77 * nb) for j in range(p)] for i in range(p)]
    )
    xy = np.stack([np.bincount(cell, D[:, i] * y, 77 * nb) for i in range(p)])
    xx, xy = xx.reshape(p, p, 77, nb), xy.reshape(p, 77, nb)
    A = np.einsum("ijsb,db->dsij", xx, w) + 1e-6 * np.eye(p)
    return np.linalg.solve(A, np.einsum("isb,db->dsi", xy, w)[..., None])[..., 0]


def weather():
    a = panel()
    f, y = frame(a), observed(a)[0]
    ahead, past = daily_windows(a)
    old, old_past = daily_windows(a, 364)
    nb = f["block"].max() + 1
    w = np.random.default_rng(3).exponential(size=(DRAWS + 1, nb))
    w[0] = 1
    half = np.stack([np.arange(nb) % 2 == h for h in (0, 1)]).astype(float)
    g4 = four(a)
    dose = {k: v(ahead) for k, v in DOSES.items()}
    surprise = {k: dose[k] - expected(a, k, ahead, past) for k in DOSES}
    placebo = {k: DOSES[k](old) - expected(a, k, old, old_past) for k in DOSES}
    e = {k: errors(a, k) for k in ("flag", "temperature")}
    print(
        "s.d. of the surprise by lead",
        {k: np.nanstd(v, (0, 1)).round(2) for k, v in surprise.items()},
    )
    setups = {
        "readings, within month and type of day": (y, dose, "cell"),
        "error of the forecast without weather": (e["flag"], surprise, "site"),
        "same, placebo weather of the year before": (e["flag"], placebo, "site"),
        "error of the forecast with temperature": (e["temperature"], surprise, "site"),
    }
    rows, keep = [], {}
    for name, (v, d, how) in setups.items():
        for lead in (0, 2, 6):
            ok = (f["use"] & np.isfinite(v) & np.isfinite(ahead))[..., lead]
            site, block = f["site"][..., lead][ok], f["block"][..., lead][ok]
            cell = (
                pd.factorize(site * 10**8 + f["code"][..., lead][ok])[0] if how == "cell" else site
            )
            D = np.stack([within(d[k][..., lead][ok].astype(float), cell) for k in DOSES], 1)
            yy = within(v[..., lead][ok].astype(float), cell)
            b, s = slopes(yy, D, site, block, w), slopes(yy, D, site, block, half)
            for j, k in enumerate(DOSES):
                keep[name, lead, k] = b[0, :, j]
                for g, label in enumerate(
                    [
                        "acute without CHP",
                        "acute with CHP",
                        "other inpatient",
                        "other clinical",
                        "all without acute CHP",
                    ]
                ):
                    m = (g4 == g) if g < 4 else (g4 != 1)
                    q = b[:, m, j].mean(1)
                    r = np.corrcoef(pd.Series(s[0, m, j]).rank(), pd.Series(s[1, m, j]).rank())[
                        0, 1
                    ]
                    rows.append(
                        (
                            name,
                            lead + 1,
                            k,
                            label,
                            q[0],
                            *np.percentile(q[1:], [2.5, 97.5]),
                            q[1:].std(),
                            r,
                            m.sum(),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=[
            "method",
            "lead",
            "dose",
            "group",
            "slope",
            "lo",
            "hi",
            "se",
            "half_agreement",
            "sites",
        ],
    )
    t.to_csv(OUT / "baseline_weather.csv", index=False)
    np.savez(
        PRIVATE / "baseline_slopes.npz",
        **{f"{n}|{lead}|{k}": v for (n, lead, k), v in keep.items()},
    )
    print(t[t.group.eq("all without acute CHP")].round(3).to_string())


def steps():
    import ruptures as rpt

    a = panel()
    e = {k: errors(a, k) for k in ("flag", "temperature")}
    y = 100 * a["y"] / a["scale"]
    n = len(y) // 48
    day = np.where(
        np.isfinite(y[: n * 48]).reshape(n, 48, 77).mean(1) > 0.9,
        np.nanmean(y[: n * 48].reshape(n, 48, 77), 1),
        np.nan,
    )
    dates = pd.to_datetime(a["wall"][: n * 48 : 48])
    ts = a["split"][4] // 48
    issue_day = a["anchors"] // 48
    rows = []
    t, _, start = era5(a)
    h0 = int((a["wall"][0] - start) // (2 * HALF))
    T = t[h0 : h0 + 24 * n].reshape(n, 24, 77).mean(1)
    for j in range(77):
        s = pd.Series(day[:, j]).interpolate(limit=3)
        # Weather and calendar are removed first, so that a step is a change of the level and not a season.
        X = np.column_stack(
            [
                np.ones(n),
                np.maximum(T[:, j] - 16, 0),
                np.maximum(12 - T[:, j], 0),
                *(dates.dayofweek.to_numpy() == k for k in range(6)),
            ]
        ).astype(float)
        ok = s.notna().to_numpy() & np.isfinite(X).all(1)
        if ok.sum() < 700:
            continue
        r = np.full(n, np.nan)
        r[ok] = s[ok] - X[ok] @ np.linalg.lstsq(X[ok], s[ok].to_numpy(), rcond=None)[0]
        x = r[ok]
        where = np.flatnonzero(ok)
        sigma = 1.4826 * np.median(np.abs(np.diff(x) - np.median(np.diff(x)))) / np.sqrt(2)
        cuts = [
            0,
            *rpt.KernelCPD(kernel="linear", min_size=42)
            .fit(x[:, None])
            .predict(pen=10 * sigma**2 * np.log(len(x))),
        ]
        for i in range(1, len(cuts) - 1):
            size = x[cuts[i] : cuts[i + 1]][:56].mean() - x[cuts[i - 1] : cuts[i]][-56:].mean()
            d = where[cuts[i]]
            if abs(size) < 10 or d < ts + 14 or d > ts + 330:
                continue
            for k, v in e.items():
                base = np.nanmean(v[(issue_day >= d - 28) & (issue_day < d - 7), j, 0])
                for lo, hi in [(-7, 0), (0, 3), (3, 7), (7, 14), (14, 28), (28, 56)]:
                    m = (issue_day >= d + lo) & (issue_day < d + hi)
                    for lead in (0, 6):
                        rows.append(
                            (
                                j,
                                d,
                                size,
                                k,
                                lo,
                                hi,
                                lead + 1,
                                (np.nanmean(v[m, j, lead]) - base) / size,
                            )
                        )
    t = pd.DataFrame(rows, columns=["j", "day", "size", "forecast", "lo", "hi", "lead", "share"])
    print("steps", t[["j", "day"]].drop_duplicates().shape[0], "sites", t.j.nunique())
    rng, out = np.random.default_rng(4), []
    for k, g in t.groupby(["forecast", "lead", "lo", "hi"]):
        g = g[np.isfinite(g.share)]
        by = g.groupby("j").share.mean().to_numpy()
        q = [np.median(rng.choice(by, len(by))) for _ in range(2000)]
        out.append((*k, np.median(by), *np.percentile(q, [2.5, 97.5]), len(g), len(by)))
    out = pd.DataFrame(
        out,
        columns=["forecast", "lead", "from_day", "to_day", "share", "lo", "hi", "steps", "sites"],
    )
    out.to_csv(OUT / "baseline_steps.csv", index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    {"weather": weather, "steps": steps}[sys.argv[1]]()
