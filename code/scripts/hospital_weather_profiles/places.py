"""Differences between places: national returns and the seven-day forecasts at the study sites.

1. National (ERIC 2024/25, repeated with 2025/26; ``national.table``): electricity per floor area,
   London against the rest of England, north against south without London, rural against urban
   without London. Before and after accounting for site type, size, age, CHP and temperature.
2. Study sites: CRPS of Chronos-3 Large from meter history alone by lead day, for latitude thirds
   and for rural and urban sites, as observed and with the same mix of services (11, 26 and 40).

Intervals: 3,999 exponential reweightings of trusts. Writes national_places.csv, places_crps.csv and
places_crps_differences.csv to fig5_weather/data (aggregates only).
"""

import sys

import numpy as np
import pandas as pd
from national import STEPS, design, table
from profiles import HOME, load
from rural_urban import classify

DRAWS = 3999
MIX = np.array([11, 26, 40]) / 77


def national():
    rows = []
    for year, start in (("2024_25", "2024-04-01"), ("2025_26", "2025-04-01")):
        d = table(year, start)
        d = d.join(classify(d.latitude, d.longitude))
        print(d.metres.describe(percentiles=[0.95, 0.99]).round(0).to_dict(), d.kind.value_counts())
        london, rural = d.nhs.eq("LONDON"), d.kind.eq("rural")
        print("rural in London", int((london & rural).sum()))
        north = d.region.eq("North")
        for name, use, one in (
            ("London", london | True, london),
            ("North", ~london & d.region.ne("Midlands"), north),
            ("Rural", ~london, rural),
        ):
            s = d[use].reset_index(drop=True)
            z = one[use].to_numpy(float)
            code, trusts = pd.factorize(s.trust_code)
            rng = np.random.default_rng(20261222)
            W = np.r_[[np.ones(len(s))], rng.exponential(size=(DRAWS, len(trusts)))[:, code]]
            y = s.ly.to_numpy()
            for label, controls in (STEPS[0], STEPS[2], STEPS[3]):
                X = np.c_[z, design(s, controls)]
                A = np.einsum("bi,ij,ik->bjk", W, X, X, optimize=True)
                b = np.linalg.solve(A, (W @ (X * y[:, None]))[..., None])[:, 0, 0]
                v = 100 * np.expm1(b)
                lo, hi = np.percentile(v[1:], [2.5, 97.5])
                rows.append(
                    dict(
                        year=year,
                        comparison=name,
                        controls=label,
                        sites=int(z.sum()),
                        reference_sites=int((1 - z).sum()),
                        trusts=s.trust_code[z > 0].nunique(),
                        pct=v[0],
                        lo95=lo,
                        hi95=hi,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(HOME / "data/national_places.csv", index=False, float_format="%.6g")
    print(out.round(1).to_string())


def spread():
    """Quantiles of kWh per m2 by place, 2024/25 (public returns, groups of at least 100 sites)."""
    d = table("2024_25", "2024-04-01")
    d = d.join(classify(d.latitude, d.longitude))
    rest, rural = ~d.nhs.eq("LONDON"), d.kind.eq("rural")
    places = {
        "London": ~rest,
        "Rest of England": rest,
        "North": rest & d.region.eq("North"),
        "South": rest & d.region.eq("South"),
        "Rural": rest & rural,
        "Urban": rest & ~rural,
    }
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    rows = [
        [k, int(m.sum()), d.trust_code[m].nunique(), *d.y[m].quantile(q)] for k, m in places.items()
    ]
    out = pd.DataFrame(
        rows, columns=["place", "sites", "trusts", "q10", "q25", "q50", "q75", "q90"]
    )
    out.to_csv(HOME / "data/national_spread.csv", index=False, float_format="%.5g")
    print(out.round(0).to_string())


def percentile():
    """Quantile score of the 99th percentile of the daily peak with three sets of inputs."""
    w = np.random.default_rng(20261221).exponential(size=(3999, 29))
    rows, kept = [], {}
    for run in ("large", "flag", "temperature"):
        with np.load(HOME.parent / f"fig4_peaks/private/peak_{run}.npz") as f:
            t = f["total"][..., [0, 6]]
        t = np.concatenate([t, t.sum(2, keepdims=True)], 2)
        b = np.einsum("bg,gskc->bskc", w, t)
        kept[run] = np.r_[
            [100 * (t.sum(0)[..., 1] / t.sum(0)[..., 0]).mean(0)],
            100 * (b[..., 1] / b[..., 0]).mean(1),
        ]
        ref = {"flag": "large", "temperature": "flag"}.get(run)
        for k in range(8):
            z = kept[run][:, k]
            row = dict(
                run=run,
                day=k + 1 if k < 7 else "all",
                score_pct=z[0],
                lo95=np.quantile(z[1:], 0.025),
                hi95=np.quantile(z[1:], 0.975),
            )
            if ref:
                c = z - kept[ref][:, k]
                row |= dict(
                    change_pp=c[0],
                    change_lo95=np.quantile(c[1:], 0.025),
                    change_hi95=np.quantile(c[1:], 0.975),
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(HOME / "data/loss99_inputs.csv", index=False, float_format="%.6g")
    print(out.round(2).to_string())


def forecasts():
    a = load("main")
    r = pd.read_csv(HOME.parents[4] / "hospital_forecast_v2/roster.csv").sort_values("j")
    service = np.asarray(a["service"])
    band = pd.qcut(a["coords"][:77, 0], 3, labels=["southern", "middle", "northern"]).astype(str)
    kind = classify(a["coords"][:77, 0], a["coords"][:77, 1]).kind.to_numpy()
    print(pd.crosstab(kind, service), pd.crosstab(kind, band))
    print("trusts", {k: r.trust[kind == k].nunique() for k in ("rural", "urban")})
    with np.load(HOME.parent / "fig4_peaks/private/large.npz") as f:
        t = f["total"].sum(0)
    t = np.stack([t[:, 48 * k : 48 * k + 48].sum(1) for k in range(7)] + [t.sum(1)], 1)
    crps = 100 * t[..., 1] / t[..., 0]
    code, trusts = pd.factorize(r.trust)
    rng = np.random.default_rng(20261222)
    W = np.r_[[np.ones(77)], rng.exponential(size=(DRAWS, len(trusts)))[:, code]]

    def mean(m):
        return (W[:, m] @ crps[m]) / W[:, m].sum(1)[:, None]

    def summary(z):
        return dict(
            mean=z[0], lo95=np.nanpercentile(z[1:], 2.5), hi95=np.nanpercentile(z[1:], 97.5)
        )

    got, rows, gaps = {}, [], []
    for group, label in [(band, b) for b in ("northern", "middle", "southern")] + [
        (kind, k) for k in ("rural", "urban")
    ]:
        m = group == label
        parts = [mean(m & (service == s)) if (m & (service == s)).any() else None for s in range(3)]
        for how in ("observed", "same services"):
            if how == "observed":
                z = mean(m)
            elif any(p is None for p in parts):
                continue
            else:
                z = sum(k * p for k, p in zip(MIX, parts, strict=True))
            got[label, how] = z
            for k in range(8):
                rows.append(
                    dict(
                        place=label,
                        version=how,
                        sites=int(m.sum()),
                        day=k + 1 if k < 7 else "week",
                        **summary(z[:, k]),
                    )
                )
    for one, two in (("northern", "southern"), ("rural", "urban")):
        for how in ("observed", "same services"):
            if (one, how) in got and (two, how) in got:
                z = got[one, how] - got[two, how]
                gaps += [
                    dict(
                        comparison=f"{one} minus {two}",
                        version=how,
                        day=k + 1 if k < 7 else "week",
                        **summary(z[:, k]),
                    )
                    for k in range(8)
                ]
    pd.DataFrame(rows).to_csv(HOME / "data/places_crps.csv", index=False, float_format="%.6g")
    g = pd.DataFrame(gaps)
    g.to_csv(HOME / "data/places_crps_differences.csv", index=False, float_format="%.6g")
    print(
        pd.DataFrame(rows)
        .pivot(index=["place", "version"], columns="day", values="mean")
        .round(2)
        .to_string()
    )
    print(g[g.day.isin([1, 7, "week"])].round(2).to_string())


if __name__ == "__main__":
    {"national": national, "spread": spread, "percentile": percentile, "forecasts": forecasts}[
        sys.argv[1]
    ]()
