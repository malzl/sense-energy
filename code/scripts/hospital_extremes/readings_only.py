"""What the meter readings show without any forecast: spells, nights, sunshine, dates of highest demand, sites against estate.

All readings (March 2023 to May 2026), realised temperature (ERA5). Demand in % of the mean demand of the site. Comparisons hold the site, the
month of the record and the kind of day fixed. Bank holidays and the turn of the year are left out. "Demand-weighted" weights each site by its mean
demand, so it describes the sum over the sites. Intervals: bootstrap of fortnights of days; for contrasts, dates and trusts are resampled.

    python readings_only.py [hours|chp|spells|nights|sun|top|contrasts ...]        writes readings_<name>.csv (groups only)
"""

import sys

import numpy as np
import pandas as pd
from response import ci, curve, within
from rich_weather import hourly
from scenario_base import HALF, HOME, PRIVATE, four, panel
from sites import daily


def load():
    a = panel()
    day, use, kind, T, y = daily(a)
    x, start = hourly(a)
    n, first = len(day), (a["utc"][0] - start) // (2 * HALF)
    more = {
        k: x[k][first : first + 24 * n].reshape(n, 24, 77)
        for k in ("sun_mean", "rain_mean", "humidity_mean", "wind_mean")
    }
    code = ((day.year * 100 + day.month) * 10 + kind).to_numpy()
    return a, day, use, kind, T, y, more, code


def groups(a):
    g, w = four(a), np.asarray(a["scale"], float)
    one = np.ones(77)
    return {
        "All sites": (g >= 0, one), "All sites, demand-weighted": (g >= 0, w), "Without acute CHP, demand-weighted": (g != 1, w),
        "Acute, without CHP": (g == 0, one), "Acute, with CHP": (g == 1, one), "Other inpatient": (g == 2, one), "Other clinical": (g == 3, one), "Without acute CHP": (g != 1, one),
    }  # fmt: skip


def regress(v, terms, controls, days, sites, weight, code):
    """Coefficients of the terms; v, terms and controls are [day, site]."""
    at = np.ix_(days, sites)
    z = v[at].ravel().astype(float)
    q = np.stack([t[at].ravel() for t in terms] + [t[at].ravel() for t in controls], -1)
    ok = np.isfinite(z) & np.isfinite(q).all(1)
    cell = pd.factorize((sites[None] * 10**7 + code[days][:, None]).ravel()[ok])[0]
    s = np.sqrt(
        np.broadcast_to(weight[sites] / weight[sites].mean(), (len(days), len(sites))).ravel()[ok]
    )[:, None]
    block = np.repeat(days[:, None] // 14, len(sites), 1).ravel()[ok]
    X = within(q[ok], cell) * s
    keep = [
        i
        for i in range(X.shape[1])
        if i < len(terms) or len(np.unique(block[np.abs(X[:, i]) > 1e-6])) > 5
    ]  # a control needs more than five fortnights
    beta, boot = stable(X[:, keep], within(z[ok], cell)[:, None] * s, block)
    n = [int((t[at].ravel()[ok] != 0).sum()) for t in terms]
    d = [
        int(
            np.unique(
                np.repeat(days[:, None], len(sites), 1).ravel()[ok][t[at].ravel()[ok] != 0]
            ).size
        )
        for t in terms
    ]
    return beta[: len(terms), 0], boot[:, : len(terms), 0], n, d


def stable(X, Y, block, draws=1000):
    """Least squares with a bootstrap of fortnights; a very small ridge, because a fortnight with rare weather can be missing in a draw."""
    ids = np.unique(block)
    A = np.stack([X[block == k].T @ X[block == k] for k in ids])
    C = np.stack([X[block == k].T @ Y[block == k] for k in ids])
    r = 1e-6 * np.diag(np.diag(A.sum(0)))
    pick = np.random.default_rng(7).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws)
    return np.linalg.solve(A.sum(0) + r, C.sum(0)), np.linalg.solve(
        np.tensordot(pick, A, 1) + r, np.tensordot(pick, C, 1)
    )


def heat_curve(X):
    c = curve(X)
    return [c[..., k] for k in range(c.shape[-1])]


def position(hot):
    """Day number within a run of hot days, and day number after its end."""
    inside, after = np.zeros(hot.shape, int), np.zeros(hot.shape, int)
    for i in range(1, len(hot)):
        inside[i] = np.where(hot[i], inside[i - 1] + 1, 0)
        after[i] = np.where(
            hot[i], 0, np.where(hot[i - 1], 1, np.where(after[i - 1] > 0, after[i - 1] + 1, 0))
        )
    return inside, after


def spells():
    a, day, use, _, T, y, _, code = load()
    X, rows = T.mean(1), []
    parts = {
        "day mean": y.mean(1),
        "daily peak": y.max(1),
        "night (00-06)": y[:, :12].mean(1),
        "working hours (09-17)": y[:, 18:34].mean(1),
    }
    for side, months, q in (("heat", (6, 7, 8), 90), ("cold", (12, 1, 2), 10)):
        k = np.isin(day.month, months)
        cut = np.nanpercentile(X[k], q, axis=0)
        inside, after = position(cut < X if q > 50 else cut > X)
        terms = {
            "day 2": inside == 2,
            "day 3": inside == 3,
            "day 4 or later": inside >= 4,
            "1 day after": after == 1,
            "2 days after": after == 2,
        }
        first = (inside == 1).astype(float)
        days = np.flatnonzero(
            use & np.isin(day.month, (5, 6, 7, 8, 9) if q > 50 else (11, 12, 1, 2, 3))
        )
        for name, (s, w) in groups(a).items():
            for part, v in parts.items():
                beta, boot, n, d = regress(
                    v,
                    [t.astype(float) for t in terms.values()] + [first],
                    heat_curve(X),
                    days,
                    np.flatnonzero(s),
                    w,
                    code,
                )
                for i, t in enumerate(terms):
                    base = (
                        len(terms) if t.startswith("day") else None
                    )  # days 2 and later against day 1; days after against usual days
                    e = beta[i] - (beta[base] if base else 0)
                    b = boot[:, i] - (boot[:, base] if base else 0)
                    rows.append((side, name, part, t, e, *ci(b), n[i], d[i]))
    return pd.DataFrame(
        rows, columns=["side", "group", "part", "day", "change", "lo", "hi", "site_days", "dates"]
    )


def nights():
    a, day, use, _, T, y, _, code = load()
    noon, night = T[:, 18:42].mean(1), T[:, :12].mean(1)
    rows = []
    warm = np.isin(day.month, (6, 7, 8))
    hot = noon > np.nanpercentile(noon[warm], 75, axis=0)
    low, high = (
        np.nanpercentile(np.where(hot & warm[:, None], night, np.nan), p, axis=0)
        for p in (33.3, 66.7)
    )
    days = np.flatnonzero(use & np.isin(day.month, (5, 6, 7, 8, 9)))
    slope = np.where(hot, night - np.nanmean(np.where(hot, night, np.nan), 0), 0)
    flat = np.where(~hot, night, 0)
    for name, (s, w) in groups(a).items():
        for part, v in {
            "same night (00-06)": y[:, :12].mean(1),
            "following daytime (09-21)": y[:, 18:42].mean(1),
            "day mean": y.mean(1),
        }.items():
            c = [*heat_curve(noon), flat, hot.astype(float)]
            beta, boot, n, d = regress(v, [slope], c, days, np.flatnonzero(s), w, code)
            rows.append(
                (
                    name,
                    part,
                    "per deg C of the night, hot days",
                    beta[0],
                    *ci(boot[:, 0]),
                    n[0],
                    d[0],
                )
            )
            t = [(hot & (night > high)).astype(float), (hot & (night < low)).astype(float)]
            beta, boot, n, d = regress(
                v, t, [*heat_curve(noon), hot.astype(float)], days, np.flatnonzero(s), w, code
            )
            rows.append(
                (
                    name,
                    part,
                    "warm minus cool night, hot days",
                    beta[0] - beta[1],
                    *ci(boot[:, 0] - boot[:, 1]),
                    n[0] + n[1],
                    d[0] + d[1],
                )
            )
    print(
        "cool and warm nights before hot days, deg C",
        np.nanmean(np.where(hot & (night < low), night, np.nan)).round(1),
        np.nanmean(np.where(hot & (night > high), night, np.nan)).round(1),
    )
    return pd.DataFrame(
        rows, columns=["group", "part", "measure", "change", "lo", "hi", "site_days", "dates"]
    )


def sun():
    """Irradiance at the same temperature: on hot and on mild days, for sites with and without solar panels or CHP."""
    a, day, use, _, T, y, more, code = load()
    solar = (
        pd.read_parquet(PRIVATE / "clusters_matrix_2025_26.parquet")
        .drop_duplicates("site")
        .set_index("site")
        .reindex(a["site"])["n_solar"]
        .to_numpy(float)
    )
    g = groups(a)
    one = np.ones(77)
    g |= {
        "Solar panels on site": (solar > np.nanmin(solar), one),
        "No solar panels": (solar == np.nanmin(solar), one),
    }
    noon = T[:, 18:36].mean(1)
    s, humid, wind = (
        more["sun_mean"][:, 8:18].mean(1) / 100,
        more["humidity_mean"][:, 8:18].mean(1),
        more["wind_mean"][:, 8:18].mean(1),
    )
    hot, rows = noon > 20, []
    v = y[:, 18:36].mean(1)
    for season, months in (
        ("May to September", (5, 6, 7, 8, 9)),
        ("November to February", (11, 12, 1, 2)),
    ):
        days = np.flatnonzero(use & np.isin(day.month, months))
        terms = (
            {"above 20 deg C": np.where(hot, s, 0), "below 20 deg C": np.where(hot, 0, s)}
            if season[0] == "M"
            else {"all days": s}
        )
        for name, (k, w) in g.items():
            beta, boot, n, d = regress(
                v,
                list(terms.values()),
                [*heat_curve(noon), humid, wind, hot.astype(float)],
                days,
                np.flatnonzero(k),
                w,
                code,
            )
            for i, t in enumerate(terms):
                rows.append((season, name, t, beta[i], *ci(boot[:, i]), n[i], d[i], int(k.sum())))
    return pd.DataFrame(
        rows,
        columns=["season", "group", "days", "change", "lo", "hi", "site_days", "dates", "sites"],
    )


def hours():
    """Demand by time of day and daily mean temperature, against days of 12 to 14 deg C at the same site, in the same year and on the same kind of day.

    Descriptive: it contains everything that changes with the season (daylight, holidays), not only temperature."""
    a, day, use, kind, T, y, _, _ = load()
    X, edge, rows = T.mean(1), np.arange(-4, 28.1, 2.0), []
    bins = np.digitize(X, edge) - 1
    bins[(edge[0] > X) | (edge[-1] <= X) | ~np.isfinite(X)] = -1
    ref, n = int(np.flatnonzero(edge == 12)[0]), len(edge) - 1
    year = (day.year - day.year.min()).to_numpy()
    for name, (s, w) in groups(a).items():
        sites = np.flatnonzero(s)
        days = np.flatnonzero(use)
        b = bins[np.ix_(days, sites)].ravel()
        v = y[days][:, :, sites].transpose(0, 2, 1).reshape(-1, 48).astype(float)
        cell = (
            (sites[None] * 100 + year[days][:, None]) * 10 + np.asarray(kind)[days][:, None]
        ).ravel()
        ok = (b >= 0) & np.isfinite(v).all(1)
        weight = np.broadcast_to(w[sites] / w[sites].mean(), (len(days), len(sites))).ravel()[ok]
        D = np.eye(n)[b[ok]]
        date = np.repeat(days, len(sites))[ok]
        many = np.array([len(np.unique(date[D[:, i] > 0])) for i in range(n)])
        r = np.sqrt(weight)[:, None]
        c = pd.factorize(cell[ok])[0]
        q = within(D, c) * r
        keep = [i for i in range(n) if i != ref and many[i] > 0]
        beta = np.linalg.lstsq(q[:, keep], within(v[ok], c) * r, rcond=None)[0]
        for i, e in enumerate(range(n)):
            z = (
                beta[keep.index(i)]
                if i in keep
                else np.zeros(48)
                if i == ref
                else np.full(48, np.nan)
            )
            rows += [(name, edge[e], h / 2, z[h], int(many[i])) for h in range(48)]
    return pd.DataFrame(rows, columns=["group", "temperature", "hour", "change", "dates"])


def chp():
    """How much of the reaction of acute hospitals with CHP could be a change of their own generation? Bounds from the size of the units in ERIC."""
    a, day, use, _, T, y, _, code = load()
    e = (
        pd.read_parquet(HOME.parents[4] / "code/data/interim/eric_2025_26_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        .reindex(a["site"])
    )
    e1 = (
        pd.read_parquet(HOME.parents[4] / "code/data/interim/eric_2024_25_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        .reindex(a["site"])
    )
    k = np.flatnonzero(four(a) == 1)
    kw = 2 * np.asarray(a["scale"], float)  # mean grid demand in kW
    out = (
        e.chp_elec_output_kwh.where(e.chp_elec_output_kwh > 0).fillna(e1.chp_elec_output_kwh) / 8760
    ).to_numpy(float)
    size = e.chp_elec_kw.where(e.chp_elec_kw > 0).fillna(e1.chp_elec_kw).to_numpy(float)
    X, v = T.mean(1), y.mean(1)
    rows = []
    for side, months, sign in (("heat", (6, 7, 8), -1), ("cold", (12, 1, 2), 1)):
        d = np.flatnonzero(use & np.isin(day.month, months))
        rise = np.full(77, np.nan)
        for j in k:
            ok = d[np.isfinite(v[d, j]) & np.isfinite(X[d, j])]
            pick = ok[np.argsort(sign * X[ok, j])[: max(round(0.05 * len(ok)), 1)]]
            rest = np.setdiff1d(ok, pick)
            r = [
                v[i, j] - v[rest[code[rest] == code[i]], j].mean()
                for i in pick
                if (code[rest] == code[i]).sum() >= 2
            ]
            rise[j] = np.mean(r) * kw[j] / 100
        ok = k[np.isfinite(rise[k]) & np.isfinite(out[k])]
        rows.append(
            (
                side,
                len(k),
                len(ok),
                rise[ok].sum(),
                out[ok].sum(),
                size[ok].sum(),
                kw[ok].sum(),
                100 * rise[ok].sum() / out[ok].sum(),
                int((rise[ok] > out[ok]).sum()),
            )
        )
    print(
        "ERIC output for",
        int(np.isfinite(out[k]).sum()),
        "of",
        len(k),
        "; output as share of grid plus own generation",
        (out[k] / (out[k] + kw[k])).round(2),
    )
    return pd.DataFrame(
        rows,
        columns=[
            "side",
            "hospitals",
            "with_eric",
            "rise_kw",
            "mean_output_kw",
            "size_kw",
            "grid_kw",
            "rise_as_share_of_output",
            "above_output",
        ],
    )


def top():
    """On which days is demand highest? Share of the 5% of days with the highest demand that are hot, cold or neither."""
    a, day, _, _, T, y, _, _ = load()
    X, rows, rng = T.mean(1), [], np.random.default_rng(4)
    trust = pd.factorize(a["trust"])[0]
    share = {}
    for what, v in (("day mean", y.mean(1)), ("daily peak", y.max(1))):
        got = []
        for y0 in (2023, 2024, 2025):
            k = (day >= f"{y0}-06-01") & (day < f"{y0 + 1}-05-08")
            z, x = v[k], X[k]
            ok = np.isfinite(z)
            enough = ok.mean(0) > 0.9
            z = np.where(ok, z, -np.inf)
            high = z >= np.sort(z, 0)[-round(0.05 * k.sum())]
            hot, cold = x >= np.percentile(x, 90, 0), x <= np.percentile(x, 10, 0)
            got.append(
                [np.where(enough, (high & c).sum(0) / high.sum(0), np.nan) for c in (hot, cold)]
            )
        share[what] = 100 * np.nanmean(np.array(got), 0)
    for what, v in share.items():
        for name, (s, w) in groups(a).items():
            u = rng.exponential(size=(2000, 18))[:, trust]
            u[0] = 1
            for i, c in enumerate(("hottest 10% of days", "coldest 10% of days")):
                k = s & np.isfinite(v[i])
                b = (u[:, k] * w[k]) @ v[i][k] / (u[:, k] @ w[k])
                rows.append(
                    (
                        what,
                        name,
                        c,
                        b[0],
                        *np.percentile(b[1:], [2.5, 97.5]),
                        int(k.sum()),
                        int(np.sum(v[i][k] > 50)),
                    )
                )
    return pd.DataFrame(
        rows, columns=["demand", "group", "days", "share", "lo", "hi", "sites", "sites_above_half"]
    )


def contrasts():
    """The five hottest and coldest dates of each season, the same at every site, against other days of the month at the site."""
    a, day, use, _, T, y, _, code = load()
    X, v = T.mean(1), y.mean(1)
    m, trust = np.nanmean(X, 1), pd.factorize(a["trust"])[0]
    out, rows = {}, []
    for side, months in (("heat", (6, 7, 8)), ("cold", (12, 1, 2))):
        got, warm = [], []
        season = day.year + ((day.month == 12) if side == "cold" else 0)
        for s in np.unique(season[np.isin(day.month, months)]):
            k = np.flatnonzero(use & np.isin(day.month, months) & (season == s))
            if len(k) < 60:
                continue
            pick = k[np.argsort(-m[k] if side == "heat" else m[k])[:5]]
            rest = np.setdiff1d(k, pick)
            for i in pick:
                r = rest[code[rest] == code[i]]
                n = np.isfinite(v[r]).sum(0)
                got.append(np.where(n >= 2, v[i] - np.nanmean(v[r], 0), np.nan))
                warm.append((s, i, X[i].mean() - X[r].mean()))
        out[side] = np.array(got)
        print(
            side,
            "dates",
            len(got),
            "seasons",
            sorted({int(w[0]) for w in warm}),
            "difference in deg C",
            np.mean([w[2] for w in warm]).round(1),
        )
    rng = np.random.default_rng(8)
    enough = np.all([np.isfinite(v).sum(0) >= 8 for v in out.values()], 0)
    for name, (s, w) in groups(a).items():
        k, boot = s & enough, {}
        for side, v in out.items():
            z, ok = np.nan_to_num(v[:, k]), np.isfinite(v[:, k])
            b = []
            for i in range(2001):
                d = rng.exponential(size=len(z)) if i else np.ones(len(z))
                t = (rng.exponential(size=18) if i else np.ones(18))[trust[k]] * w[k]
                site = (d @ z) / np.maximum(d @ ok, 1e-9)
                b.append((t @ site) / t.sum())
            boot[side] = np.array(b)
            rows.append(
                (
                    name,
                    side,
                    b[0],
                    *np.percentile(b[1:], [2.5, 97.5]),
                    int(k.sum()),
                    w[k].sum() / w.sum(),
                )
            )
        d = boot["heat"] - boot["cold"]
        rows.append(
            (
                name,
                "heat minus cold",
                d[0],
                *np.percentile(d[1:], [2.5, 97.5]),
                int(k.sum()),
                w[k].sum() / w.sum(),
            )
        )
    return pd.DataFrame(
        rows, columns=["group", "side", "change", "lo", "hi", "sites", "weight_share"]
    )


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 400)
    tasks = dict(
        hours=hours, chp=chp, spells=spells, nights=nights, sun=sun, top=top, contrasts=contrasts
    )
    for name in sys.argv[1:] or tasks:
        t = tasks[name]()
        t.to_csv(HOME / f"readings_{name}.csv", index=False)
        print(f"\n{name}\n{t.round(2).to_string(index=False)}", flush=True)
