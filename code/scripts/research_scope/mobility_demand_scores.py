"""Score the fixed site, trust and English-estate estimands on paired forecast dates."""

import numpy as np
import pandas as pd
from mobility_demand_learners import ARMS, EXPOSURES
from mobility_demand_panel import DEST, estate

DAYS = pd.date_range("2024-07-01", "2024-12-31")
rng = np.random.default_rng(20261127)
ix = (rng.integers(len(DAYS), size=(1000, 14))[:, :, None] + np.arange(14)).reshape(1000, -1)[
    :, : len(DAYS)
] % len(DAYS)
WEIGHTS = np.vstack(
    [np.ones(len(DAYS)), np.array([np.bincount(i, minlength=len(DAYS)) for i in ix])]
)
CONTRASTS = [
    ("chronos", "chronos"),
    ("history", "chronos"),
    ("weather", "history"),
    ("temp_only", "history"),
    ("rain_only", "history"),
    ("weather", "rain_only"),
    ("weather", "temp_only"),
    ("estate", "weather"),
    ("visits", "estate"),
    ("roads", "estate"),
    ("full", "estate"),
    ("full", "chronos"),
    ("forecast_visits", "full"),
    ("full", "without_buildings"),
    ("full", "roads"),
    ("full", "visits"),
]


def ci(est):
    finite = est[1:][np.isfinite(est[1:])]
    return np.quantile(finite, [0.025, 0.975]) if len(finite) >= 950 else (np.nan, np.nan)


def group_list(meta):
    h = meta.dropna(subset=["hospital_type"])
    yield "sample", "All metered sites", meta.index
    yield "sample", "Inpatient hospitals", h.index
    for field in ("cluster", "hospital_type", "trust_id"):
        for name, g in h.groupby(field):
            yield field, name, g.index
    for group, sites in [
        ("CHP reported", h[h.chp.gt(0)]),
        ("Zero CHP", h[h.chp.eq(0)]),
        ("Under 10,000 m²", h[h.area.lt(10000)]),
        ("At least 10,000 m²", h[h.area.ge(10000)]),
    ]:
        yield "building", group, sites.index


def national_weights(meta):
    pop = estate().hospital_type.value_counts()
    n = meta.hospital_type.value_counts()
    support = n[n >= 3].index
    counts = pop.reindex(support)
    w = meta.hospital_type.map(counts / counts.sum() / n.reindex(support)).fillna(0)
    return w, counts.sum() / pop.sum()


def scores():
    f = pd.read_parquet(DEST / "forecasts.parquet")
    meta = pd.read_csv(DEST / "roster.csv").set_index("site")
    national, share = national_weights(meta)
    levels = list(group_list(meta)) + [
        ("case_mix", "England type-weighted hospital", national[national > 0].index)
    ]
    levels.extend(("site", s, [s]) for s in meta.index)
    results = []
    daily = []

    def wide(col):
        return f.pivot(index="day", columns="site", values=col).reindex(
            index=DAYS, columns=meta.index
        )

    mats = {m: wide(m) for m in ["actual", "chronos", *ARMS]}

    def add(level, name, arm, ref, point, delta, n, days, rows, extra=None):
        lo, hi = ci(delta)
        results.append(
            dict(
                level=level,
                group=name,
                arm=arm,
                reference=ref,
                nmae=point,
                delta_pp=delta[0],
                lo=lo,
                hi=hi,
                sites=n,
                days=days,
                site_days=rows,
                **(extra or {}),
            )
        )

    with np.errstate(invalid="ignore", divide="ignore"):
        for level, name, sites in levels:
            a = mats["actual"][sites]
            den = WEIGHTS @ a.fillna(0).to_numpy()
            weight = national[sites].to_numpy() if level == "case_mix" else np.ones(len(sites))
            valid = np.isfinite(den) & (den > 0)

            def avg(vals, valid=valid, weight=weight):
                return (np.where(valid, vals, 0) * weight).sum(1) / (valid * weight).sum(1)

            err = {}
            for m in mats.keys() - {"actual"}:
                arr = (mats[m][sites] - a).abs().fillna(0)
                err[m] = 100 * avg((WEIGHTS @ arr.to_numpy()) / den)
            for arm, ref in CONTRASTS:
                add(
                    level,
                    name,
                    arm,
                    ref,
                    err[arm][0],
                    err[arm] - err[ref],
                    int(valid[0].sum()),
                    int(a.notna().any(axis=1).sum()),
                    int(a.count().sum()),
                )
        # A common set of members is required before summing forecasts and verifying the sum.
        ports = [("trust_portfolio", n, ids) for kind, n, ids in levels if kind == "trust_id"]
        h = meta.dropna(subset=["hospital_type"])
        ports += [
            ("portfolio", "Metered inpatient portfolio", h.index),
            ("national_index", "England type-weighted daily index", national[national > 0].index),
        ]
        for kind, name, sites in ports:
            a = mats["actual"][sites]
            ok = a.notna().all(axis=1)
            if not ok.any():
                continue
            w = (
                national[sites] / meta.loc[sites, "scale"]
                if kind == "national_index"
                else pd.Series(1.0, index=sites)
            )
            values = {m: x[sites].mul(w).sum(axis=1).where(ok) for m, x in mats.items()}
            truth = values["actual"]
            for day in DAYS[ok]:
                daily.append(
                    dict(
                        level=kind,
                        group=name,
                        day=day,
                        sites=len(sites),
                        **{m: v.loc[day] for m, v in values.items()},
                    )
                )
            den = WEIGHTS @ truth.fillna(0).to_numpy()
            err = {
                m: 100 * (WEIGHTS @ (v - truth).abs().fillna(0).to_numpy()) / den
                for m, v in values.items()
            }
            for arm, ref in CONTRASTS:
                add(
                    kind,
                    name,
                    arm,
                    ref,
                    err[arm][0],
                    err[arm] - err[ref],
                    len(sites),
                    int(ok.sum()),
                    int(ok.sum()) * len(sites),
                )
        h = f.dropna(subset=["hospital_type"])
        for name, part in [
            ("Realised heatwave", h[h.heatwave]),
            ("Realised cold spell", h[h.cold_spell]),
            ("Other dates", h[~(h.heatwave | h.cold_spell)]),
            ("D-2 visits observed", h[h.visit_lag.notna()]),
            ("Historical flow observed", h[h.usual_flow.notna()]),
            ("Both feeds observed", h[h.visit_lag.notna() & h.usual_flow.notna()]),
        ]:
            if part.empty:
                continue
            a = part.pivot(index="day", columns="site", values="actual").reindex(DAYS)
            den = WEIGHTS @ a.fillna(0).to_numpy()
            for arm, ref in CONTRASTS:
                ap = part.pivot(index="day", columns="site", values=arm).reindex(DAYS)
                rp = part.pivot(index="day", columns="site", values=ref).reindex(DAYS)
                err = 100 * (WEIGHTS @ (ap - a).abs().fillna(0).to_numpy()) / den
                delta = (
                    100 * (WEIGHTS @ ((ap - a).abs() - (rp - a).abs()).fillna(0).to_numpy()) / den
                )
                # Event dates are few and serially concentrated. Report only descriptive points.
                with np.errstate(invalid="ignore"):
                    present = den > 0
                    diff = np.nansum(delta, axis=1) / present.sum(axis=1)
                if name.startswith("Realised"):
                    diff[1:] = np.nan
                add(
                    "condition",
                    name,
                    arm,
                    ref,
                    np.nanmean(err[0]),
                    diff,
                    len(a.columns),
                    part.day.nunique(),
                    len(part),
                )
    pd.DataFrame(results).to_csv(DEST / "forecast_scores.csv", index=False)
    pd.DataFrame(daily).to_parquet(DEST / "aggregate_days.parquet", index=False)
    frame = (
        estate()
        .groupby("hospital_type")
        .size()
        .rename("england_sites")
        .to_frame()
        .join(h.groupby("hospital_type").site.nunique().rename("metered_sites"))
    )
    frame["index_supported"] = frame.metered_sites.ge(3)
    frame.to_csv(DEST / "england_support.csv")
    print("England inpatient site count represented by supported types:", share)


def slopes(adjust_date=False):
    d = pd.read_parquet(DEST / "orthogonal.parquet")
    meta = pd.read_csv(DEST / "roster.csv").set_index("site")
    if adjust_date:
        for exposure, (terms, _) in EXPOSURES.items():
            use = d.exposure.eq(exposure)
            for term in ["r_residual", *["r_" + t for t in terms]]:
                values = d.loc[use, term]
                grouped = values.groupby(d.loc[use, "day"])
                n = grouped.transform("count")
                d.loc[use, term] = values - (grouped.transform("sum") - values) / (n - 1).where(
                    n >= 5
                )
        d = d.dropna(subset=["r_residual"])
    store = {}
    support = {}
    for exposure, (ts, _) in EXPOSURES.items():
        for site, g in d[d.exposure == exposure].groupby("site"):
            if len(g) < 35:
                continue
            g = g.set_index("day").reindex(DAYS)
            mask = g.r_residual.notna().to_numpy()
            x = g[["r_" + t for t in ts]].fillna(0).to_numpy()
            y = g.r_residual.fillna(0).to_numpy()
            w = WEIGHTS * mask
            n = w.sum(1)
            # Center within each site and each bootstrap draw. Estimate both degree slopes jointly.
            sx = w @ x
            sy = w @ y
            xx = (w @ (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)).reshape(
                len(w), len(ts), len(ts)
            )
            xy = w @ (x * y[:, None])
            with np.errstate(invalid="ignore", divide="ignore"):
                gram = xx - sx[:, :, None] * sx[:, None, :] / n[:, None, None]
                rhs = xy - sx * sy[:, None] / n[:, None]
            good = (n >= 20) & np.isfinite(gram).all(axis=(1, 2))
            good[good] = np.linalg.eigvalsh(gram[good])[:, 0] > 1e-5
            coef = np.full_like(rhs, np.nan)
            coef[good] = np.linalg.solve(gram[good], rhs[good, :, None])[:, :, 0]
            for j, t in enumerate(ts):
                days = int((g[t] > 0).sum()) if exposure == "temperature" else int(mask.sum())
                if days < 12 or g["r_" + t].std() < 0.03:
                    continue
                # % change for 1 additional degree or a 10% increase in (1 + count).
                scale = 1 if exposure == "temperature" else np.log(1.1)
                store[t, site] = 100 * np.expm1(coef[:, j] * scale)
                support[t, site] = (int(mask.sum()), days)
    groups = list(group_list(meta)) + [("site", s, [s]) for s in meta.index]
    out = []
    for t in sorted({k[0] for k in store}):
        eligible = [s for key, s in store if key == t]
        nw, share = national_weights(meta.loc[eligible])
        for level, name, ids in groups + [
            ("case_mix", "England type-weighted hospital", nw[nw > 0].index)
        ]:
            ids = [s for s in ids if (t, s) in store]
            if not ids:
                continue
            wt = nw[ids].to_numpy() if level == "case_mix" else np.ones(len(ids))
            arr = np.column_stack([store[t, s] for s in ids])
            # Draws must support the same set of sites as the point estimate.
            est = arr @ wt / wt.sum()
            lo, hi = ci(est)
            out.append(
                dict(
                    level=level,
                    group=name,
                    exposure=t,
                    sites=len(ids),
                    site_days=sum(support[t, s][0] for s in ids),
                    positive_exposure_days=sum(support[t, s][1] for s in ids),
                    change_pct=est[0],
                    lo=lo,
                    hi=hi,
                    england_type_coverage=share if level == "case_mix" else np.nan,
                )
            )
    output = "within_date_responses.csv" if adjust_date else "conditional_responses.csv"
    pd.DataFrame(out).to_csv(DEST / output, index=False)


if __name__ == "__main__":
    scores()
    slopes()
    slopes(adjust_date=True)
