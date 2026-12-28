"""Which sites react most to extreme heat and cold, and at what time of day?

    python heterogeneity.py traits      one trait at a time (clinical group fixed), heterogeneity.csv
    python heterogeneity.py explained   share of the differences between sites that is predicted for left-out trusts, heterogeneity_explained.csv
    python heterogeneity.py hours       change by half-hour, models and readings, heterogeneity_hours.csv
    python heterogeneity.py spread      quantiles of the sites by group, heterogeneity_spread.csv

Outcomes by site: change on the hottest 5% of days of summer 2026 and on the coldest 5% of days of winter 2010-11 (Chronos-3 Large, mean of the
six models; % of mean demand) and the measured reaction to heat above 16 and to cold below 12 deg C (% per deg C, shrunken).
Site values are ranked, because a few sites have very large values. Intervals: exponential weights on the 18 trusts. Tables hold no single site.
"""

import sys

import numpy as np
import pandas as pd
from scenario_base import GROUPS, HOME, PRIVATE, RAM, ROOT, panel
from scipy.stats import norm, rankdata

MODELS = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]
OUTCOMES = {
    "heat, Large": "large|s2026|summer|extreme", "heat, six models": "*|s2026|summer|extreme", "heat, readings": "heat_mean",
    "cold, Large": "large|w2010|winter|extreme", "cold, six models": "*|w2010|winter|extreme", "cold, readings": "cold_mean",
}  # fmt: skip
ERIC = {  # name: column of the national matrix
    "backlog per m2": "e_backlog investment", "clinical space": "e_other clinical space", "office space": "e_office space", "medical equipment cost": "e_medical equipment cost",
    "built since 2005": "e_built since 2005", "built before 1948": "e_built before 1948", "single rooms": "e_single rooms", "LED share": "n_LED share",
    "water per m2": "e_water", "PFI or LIFT": "e_PFI or LIFT", "leased": "e_leased", "reported overheating": "o_overheating",
}  # fmt: skip


def outcomes(a):
    t = pd.read_parquet(PRIVATE / "clinical_sites.parquet").set_index("site").reindex(a["site"])
    out = {}
    with np.load(PRIVATE / "rich_sites.npz") as z:
        for name, key in OUTCOMES.items():
            if "|" not in key:
                out[name] = t[key].to_numpy(float)
            elif key[0] == "*":
                out[name] = np.nanmean([z[m + key[1:]] for m in MODELS], 0)
            else:
                out[name] = z[key]
    return out, t


def traits(a):
    sys.path.append(str(ROOT / "code/scripts/hospital_weather_profiles"))
    from place_contrasts import traits as places

    out, t = outcomes(a)
    sets, g, chp = places(a)
    x = (
        pd.read_parquet(PRIVATE / "clusters_matrix_2025_26.parquet")
        .drop_duplicates("site")
        .set_index("site")
        .reindex(a["site"])
    )
    log = lambda v: np.log(np.where(v > 0, v, np.nan))  # noqa: E731
    f = {
        "acute (against all others)": np.where(g == 0, 1.0, 0.0), "other inpatient (against other clinical)": np.where(g == 1, 1.0, np.where(g == 2, 0.0, np.nan)),
        "CHP": chp.astype(float), "latitude": a["coords"][:, 0], "northern England": np.where(sets["north"][1], sets["north"][0].astype(float), np.nan),
        "London": sets["london"][0].astype(float), "rural": sets["rural"][0].astype(float),
        "mean demand": log(np.asarray(a["scale"], float)), "floor area": log(t.gia_m2.to_numpy(float)), "building year": t.mean_build_year.to_numpy(float),
        "electricity per m2": log(t.elec_per_m2.to_numpy(float)), "heating fuel per m2": log(t.heat_per_m2.to_numpy(float)), "heat pumps": (t.heat_pumps > 0).where(t.heat_pumps.notna()).to_numpy(float),
        "weekend demand": t.weekend.to_numpy(float), "night demand": t.night.to_numpy(float), **{k: x[c].to_numpy(float) for k, c in ERIC.items()},
    }  # fmt: skip
    return out, f, g, chp


def score(v):
    """Normal scores of the ranks, mean 0 and standard deviation 1."""
    r, k = np.full(len(v), np.nan), np.isfinite(v)
    s = norm.ppf((rankdata(v[k]) - 0.5) / k.sum())
    r[k] = (s - s.mean()) / s.std()
    return r


def weights(n, draws=4000):
    w = np.random.default_rng(5).exponential(size=(draws, n))
    w[0] = 1
    return w


def slope(y, x, fixed, trust, w):
    X = np.column_stack([x, np.ones(len(x)), *fixed])
    X = X[:, [0, 1, *(i for i in range(2, X.shape[1]) if X[:, i].std() > 0)]]
    u = w[:, trust]
    b = np.linalg.solve(
        np.einsum("dn,ni,nj->dij", u, X, X) + 1e-9 * np.eye(X.shape[1]),
        np.einsum("dn,ni,n->di", u, X, y)[..., None],
    )[:, 0, 0]
    return b


def one_by_one():
    a = panel()
    out, f, g, _ = traits(a)
    trust = pd.factorize(a["trust"])[0]
    w, rows = weights(trust.max() + 1), []
    for o, v in out.items():
        for name, x in f.items():
            fixed = [] if "(against" in name else [g == 0, g == 1]
            k = np.isfinite(v) & np.isfinite(x)
            two = len(np.unique(x[k])) == 2
            if k.sum() < 30 or (two and min((x[k] == c).sum() for c in np.unique(x[k])) < 4):
                continue
            z = x[k] if two else score(x[k])
            b = slope(score(v[k]), z, [c[k] for c in fixed], trust[k], w)
            se = b[1:].std()
            rows.append(
                (
                    o,
                    name,
                    "groups" if two else "per s.d.",
                    b[0],
                    *np.percentile(b[1:], [2.5, 97.5]),
                    2 * norm.sf(abs(b[0]) / se),
                    k.sum(),
                    len(np.unique(trust[k])),
                )
            )
    t = pd.DataFrame(
        rows, columns=["outcome", "trait", "unit", "effect", "lo", "hi", "p", "sites", "trusts"]
    )
    t["q"] = 1.0
    for _, d in t.groupby("outcome"):  # false discovery rate after Benjamini and Hochberg
        d = d.sort_values("p", ascending=False)
        t.loc[d.index, "q"] = (d.p * len(d) / np.arange(len(d), 0, -1)).cummin().clip(upper=1)
    t.to_csv(HOME / "heterogeneity.csv", index=False)
    s = t.assign(
        v=[
            f"{e:+.2f} [{lo:+.2f},{h:+.2f}]{'*' if q < 0.1 else ''}"
            for e, lo, h, q in zip(t.effect, t.lo, t.hi, t.q, strict=False)
        ]
    )
    pd.set_option("display.width", 250)
    print(
        s.pivot(index="trait", columns="outcome", values="v").reindex(f)[list(OUTCOMES)].to_string()
    )
    k = [
        np.isfinite(out[i]) & np.isfinite(out[j])
        for i, j in (("heat, Large", "heat, readings"), ("cold, Large", "cold, readings"))
    ]
    print(
        "rank correlation of Large with the readings: heat",
        np.corrcoef(rankdata(out["heat, Large"][k[0]]), rankdata(out["heat, readings"][k[0]]))[
            0, 1
        ].round(2),
        "cold",
        np.corrcoef(rankdata(out["cold, Large"][k[1]]), rankdata(out["cold, readings"][k[1]]))[
            0, 1
        ].round(2),
    )


def explained():
    """Out-of-trust prediction of the differences between sites: share of squared error removed against the mean."""
    from sklearn.linear_model import RidgeCV

    a = panel()
    out, f, g, chp = traits(a)
    trust = pd.factorize(a["trust"])[0]
    group = np.column_stack([g == 0, g == 1, chp]).astype(float)
    place = np.column_stack([a["coords"], f["rural"], f["London"]]).astype(float)
    names = [
        k
        for k in f
        if k
        not in (
            "acute (against all others)",
            "other inpatient (against other clinical)",
            "CHP",
            "latitude",
            "northern England",
            "London",
            "rural",
            "weekend demand",
            "night demand",
            "mean demand",
        )
    ]
    eric = np.column_stack(
        [np.nan_to_num(score(f[k])) for k in names] + [np.isnan(f["floor area"])]
    ).astype(float)
    meter = np.column_stack(
        [score(f[k]) for k in ("weekend demand", "night demand", "mean demand")]
    )
    sets = {
        "group and CHP": [group],
        "+ place": [group, place],
        "+ ERIC": [group, eric],
        "+ load shape": [group, meter],
        "+ all": [group, place, eric, meter],
    }
    w, rows = weights(trust.max() + 1), []
    for o, v in out.items():
        own = "heat, readings" if o.startswith("heat") else "cold, readings"
        more = dict(
            sets,
            **(
                {"own measured reaction": [np.nan_to_num(score(out[own]))[:, None]]}
                if o != own
                else {}
            ),
        )
        k = np.isfinite(v)
        y = np.full(77, np.nan)
        y[k] = score(v[k])
        base = np.full(77, np.nan)
        for c in np.unique(trust):
            base[trust == c] = np.nanmean(y[trust != c])
        for name, parts in more.items():
            X = np.column_stack(parts)
            p = np.full(77, np.nan)
            for c in np.unique(trust):
                tr = k & (trust != c)
                m, s = X[tr].mean(0), X[tr].std(0)
                s = np.where(s > 0, s, 1)
                p[trust == c] = (
                    RidgeCV(np.logspace(-1, 4, 21))
                    .fit((X[tr] - m) / s, y[tr])
                    .predict((X[trust == c] - m) / s)
                )
            e, e0 = (y - p)[k] ** 2, (y - base)[k] ** 2
            u = w[:, trust[k]]
            r = 100 * (1 - (u @ e) / (u @ e0))
            rows.append((o, name, r[0], *np.percentile(r[1:], [2.5, 97.5]), k.sum()))
    t = pd.DataFrame(rows, columns=["outcome", "inputs", "explained", "lo", "hi", "sites"])
    t.to_csv(HOME / "heterogeneity_explained.csv", index=False)
    s = t.assign(
        v=[f"{e:.0f} [{lo:.0f},{h:.0f}]" for e, lo, h in zip(t.explained, t.lo, t.hi, strict=False)]
    )
    print(
        s.pivot(index="outcome", columns="inputs", values="v")
        .reindex(OUTCOMES)[[*sets, "own measured reaction"]]
        .to_string()
    )


def hours():
    """Change of the median by local half-hour on the hottest and coldest days: calendar days of the runs with their issued twins."""
    from daily_quantiles import days as mean_days
    from response import curve, fit, within
    from rich_results import FEWEST
    from run_rich import weather
    from scenario_base import HALF, era5

    a = panel()
    grp, rows = np.asarray(a["service"]), []
    block_of = {int(b): i // 14 for i, b in enumerate(a["anchors"])}
    w = np.random.default_rng(3).exponential(size=(1000, 29))
    w[0] = 1
    for event, season, months, p in (
        ("s2026", "heat", (6, 7, 8), 0.95),
        ("w2010", "cold", (12, 1, 2), 0.05),
    ):
        inside = np.isin(a["month"][a["anchors"]], months)
        T = np.where(inside[:, None, None], mean_days(a, weather(event)["temp"]), np.nan)
        cut = np.nanquantile(T.transpose(1, 0, 2).reshape(77, -1), p, axis=1)
        for m in MODELS:
            folder = RAM / "runs" / f"{m}_rich"
            num, den = np.zeros((29, 77, 48)), np.zeros((29, 77))
            for i, b in enumerate(a["anchors"]):
                f1, f0 = (folder / n / f"{b}.npz" for n in (event, "issued"))
                if not inside[i] or not f1.exists() or not f0.exists():
                    continue
                with np.load(f1) as z1, np.load(f0) as z0:
                    d = 100 * (z1["q"][..., 1].astype(float) - z0["q"][..., 1])
                off = int(-b % 48)
                d = d[:, off : off + 288].reshape(77, 6, 48)
                k = (T[i, :, :6] > cut[:, None]) if p > 0.5 else (T[i, :, :6] < cut[:, None])
                num[block_of[int(b)]] += np.where(k[..., None], np.nan_to_num(d), 0).sum(1)
                den[block_of[int(b)]] += k.sum(1)
            for g in (-1, 0, 1, 2):
                j = (grp == g) | (g < 0)
                n = den[:, j].sum(1)
                v = (w @ num[:, j].sum(1)) / np.maximum(w @ n, 1e-9)[:, None]
                ok = (n > 0).sum() >= FEWEST
                for h in range(48):
                    lo, hi = np.percentile(v[1:, h], [2.5, 97.5]) if ok else (np.nan, np.nan)
                    rows.append(
                        (season, m, "All sites" if g < 0 else GROUPS[g], h / 2, v[0, h], lo, hi)
                    )
            print(event, m, int(den.sum()), "site-days", flush=True)
        # Readings: % of mean demand for each deg C above 20 (heat) or below 4 (cold), by half-hour, all years.
    t0, _, start = era5(a)
    from sites import daily

    day, use, kind, TT, y = daily(a)
    X = TT.mean(1)
    code = ((day.year * 100 + day.month) * 10 + kind).to_numpy()
    for season, months, col in (("heat", (6, 7, 8), 4), ("cold", (12, 1, 2), 0)):
        u = np.flatnonzero(use & np.isin(day.month, months))
        for g in (-1, 0, 1, 2):
            j = np.flatnonzero((grp == g) | (g < 0))
            at = np.ix_(u, j)
            q = curve(X[at].ravel())
            z = y.transpose(0, 2, 1)[at].reshape(-1, 48).astype(float)
            c = (j[None] * 10**7 + code[u][:, None]).ravel()
            b = np.repeat(u[:, None] // 14, len(j), 1).ravel()
            ok = np.isfinite(z).all(1) & np.isfinite(q).all(1)
            cell = pd.factorize(c[ok])[0]
            q = within(q[ok], cell)
            keep = np.flatnonzero(q.std(0) > 1e-6)
            beta, boot = fit(q[:, keep], within(z[ok], cell), b[ok])
            i = int(np.flatnonzero(keep == col)[0])
            sign = 1 if season == "heat" else -1
            for h in range(48):
                lo, hi = np.percentile(sign * boot[:, i, h], [2.5, 97.5])
                rows.append(
                    (
                        season,
                        "readings, per deg C",
                        "All sites" if g < 0 else GROUPS[g],
                        h / 2,
                        sign * beta[i, h],
                        lo,
                        hi,
                    )
                )
    o = pd.DataFrame(rows, columns=["season", "source", "group", "hour", "change", "lo", "hi"])
    o.to_csv(HOME / "heterogeneity_hours.csv", index=False)
    assert HALF and start and t0 is not None
    k = o[o.source.isin(["large", "readings, per deg C"]) & (o.hour % 3 == 0)]
    pd.set_option("display.width", 220)
    print(
        k.pivot_table(
            index=["season", "source", "group"], columns="hour", values="change", sort=False
        )
        .round(1)
        .to_string()
    )


def spread():
    a = panel()
    out, _, g, _ = traits(a)
    rows = []
    for o, v in out.items():
        for c in (-1, 0, 1, 2):
            x = v[((g == c) | (c < 0)) & np.isfinite(v)]
            rows.append(
                (
                    o,
                    "All sites" if c < 0 else GROUPS[c],
                    len(x),
                    *np.percentile(x, [10, 25, 50, 75, 90]),
                    100 * (x > 0).mean(),
                )
            )
    t = pd.DataFrame(
        rows, columns=["outcome", "group", "sites", "p10", "p25", "p50", "p75", "p90", "above_zero"]
    )
    t.to_csv(HOME / "heterogeneity_spread.csv", index=False)
    print(t.round(1).to_string())


if __name__ == "__main__":
    {"traits": one_by_one, "explained": explained, "hours": hours, "spread": spread}[sys.argv[1]]()
