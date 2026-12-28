"""What the full distribution of Chronos-3 (103 quantiles, 0.1% to 99.9%) shows about extreme weather.

1. shift      change of every quantile of daily mean and daily peak demand in a scenario (scenario minus issued weather)
2. new highs  probability that the daily peak is above the highest half-hourly demand of the site in the estimation period,
              read from the quantiles (linear between them; above the last quantile the probability is set to 0.05%)
3. check      are these probabilities correct in the test period? Forecast probability against measured frequency.
4. tails      share of readings below each quantile on usual days and on days hotter than the estimation period, all models
              with stored distributions

Written on 28 December 2026 after the changes of the median had been seen (exploratory).

    python full_distribution.py [shift] [half] [highs] [tails]
"""

import sys

import numpy as np
import pandas as pd
from daily_quantiles import OUTCOMES, days, get, observed
from response import frame, windows
from rich_results import CLIMATE, FEWEST, MONTHS, interval, weights
from run_rich import weather
from scenario_base import GROUPS, HOME, RAM, panel

from grid import P  # noqa: E402 isort: skip

SCENARIOS = [
    "s2022",
    "s2026",
    "w2010",
    "c2018",
    "g2",
    "g3",
    "g4",
    "s2026g2",
    "s2026g4",
    "w2010g2",
    "w2010g4",
]
SETS = [
    ("All sites", None),
    *((g, i) for i, g in enumerate(GROUPS)),
    ("All sites except acute with CHP", "chp"),
]


def chosen(a, sites, name):
    """[issue, site, day] mask of a group of sites."""
    g3, chp = np.asarray(a["service"]), np.asarray(a["chp"]) > 0
    k = (
        np.ones(77, bool)
        if sites is None
        else ~((g3 == 0) & chp)
        if isinstance(sites, str)
        else g3 == sites
    )
    return k[None, :, None]


def seasons(name):
    event = name[:1] if name[1:2] in ("1", "2") and name[:1] in MONTHS else ""
    return (
        {{"s": "summer", "w": "winter", "c": "early spring"}[event]: MONTHS[event]}
        if event
        else CLIMATE
    )


def subsets(a, f, name):
    """Kinds of days of a scenario: all days of the season, and the hottest or coldest 5% of each site."""
    T, month = days(a, weather(name)["temp"]), f["month"]
    for season, months in seasons(name).items():
        inside = np.isin(month, months) & np.isfinite(T)
        yield season, "all", inside
        if season != "year":
            hot = season == "summer"
            x = np.where(inside, T, np.nan).transpose(1, 0, 2).reshape(77, -1)
            cut = np.nanquantile(x, 0.95 if hot else 0.05, axis=1)[None, :, None]
            yield season, "extreme", inside & (cut < T if hot else cut > T)


def intervals(v, keep, block, w):
    """As interval(), for all columns of v [issue, site, day, column] at once: mean, low, high for each column."""
    x, at = v[keep], block[keep]
    k = np.bincount(at, minlength=w.shape[1])
    t = np.stack([x[at == b].sum(0, dtype=float) for b in range(w.shape[1])])
    boot = (w @ t) / np.maximum(w @ k, 1e-9)[:, None]
    lo, hi = (
        np.percentile(boot, [2.5, 97.5], axis=0)
        if (k > 0).sum() >= FEWEST
        else np.full((2, x.shape[1]), np.nan)
    )
    return np.stack([t.sum(0) / k.sum(), lo, hi], 1)


def above(q, x):
    """Probability of a value above x [site] from the quantiles [..., site, day, level]."""
    p1 = np.r_[P, 1.0]
    k = (q <= x[:, None, None]).sum(-1)  # quantiles at or below x
    lo, hi = np.clip(k - 1, 0, 102), np.clip(k, 0, 102)
    a, b = (
        np.take_along_axis(q, lo[..., None], -1)[..., 0],
        np.take_along_axis(q, hi[..., None], -1)[..., 0],
    )
    w = np.where(b > a, (x[:, None] - a) / np.maximum(b - a, 1e-9), 0)
    below = np.where(k == 0, 0.0005, np.where(k == 103, 0.9995, p1[lo] + w * (p1[hi] - p1[lo])))
    return np.where(np.isfinite(q[..., 0]), 1 - below, np.nan)


def shift(a, f, w, models=("large", "base")):
    rows = []
    for m in models:
        now = get(a, m, "issued")
        for name in SCENARIOS:
            q = get(a, m, name)
            if q is None or now is None:
                continue
            v = q - now
            for season, kind, keep in subsets(a, f, name):
                for group, s in SETS:
                    k = keep & chosen(a, s, group) & np.isfinite(v[..., 0, 0])
                    if k.sum() < 5:
                        continue
                    for o, outcome in enumerate(OUTCOMES[:2]):
                        x = v[..., o, :]
                        rows += [
                            (m, name, season, kind, group, outcome, p, *r, k.sum())
                            for p, r in zip(P, intervals(x, k, f["block"], w), strict=False)
                        ]
                        for label, i, j in (("80% range", 11, 91), ("99% minus median", 51, 100)):
                            y = v[..., o, j] - v[..., o, i]
                            base = (now[..., o, j] - now[..., o, i])[k].mean()
                            rows.append(
                                (
                                    m,
                                    name,
                                    season,
                                    kind,
                                    group,
                                    f"{outcome}, {label}",
                                    np.nan,
                                    *(100 * np.array(interval(y, k, f["block"], w)) / base),
                                    k.sum(),
                                )
                            )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "scenario",
            "season",
            "days",
            "group",
            "outcome",
            "level",
            "change",
            "lo",
            "hi",
            "site_days",
        ],
    )
    t.to_csv(HOME / "distribution_shift.csv", index=False)
    s = t[t.days.eq("extreme") & t.group.isin(["All sites", "Acute hospitals"])]
    print(
        s[s.level.isin([0.01, 0.1, 0.5, 0.9, 0.99, 0.999])]
        .pivot_table(
            index=["model", "scenario", "season", "group", "outcome"],
            columns="level",
            values="change",
            sort=False,
        )
        .round(1)
        .to_string()
    )
    print(
        s[s.level.isna()]
        .pivot_table(
            index=["model", "scenario", "season", "group"],
            columns="outcome",
            values="change",
            sort=False,
        )
        .round(0)
        .to_string()
    )


def half(a, f, w):
    """Second check of the shift, all models: change of the 10, 50, 90 and 99% quantile of the half-hours (mean over the day)."""
    levels, rows = (0.1, 0.5, 0.9, 0.99), []
    for m in ("regression", "lightgbm", "timexer", "chronos2", "base", "large"):

        def read(name):
            out = np.full((len(a["anchors"]), 77, 7, 4), np.nan, "f")
            for i, b in enumerate(a["anchors"]):
                path = RAM / "runs" / f"{m}_rich" / name / f"{b}.npz"  # noqa: B023
                if path.exists() and use[i]:  # noqa: B023
                    with np.load(path) as z:
                        out[i] = 100 * z["q"].reshape(77, 7, 48, 4).mean(2)
            return out

        for name in ("s2022", "s2026", "w2010", "c2018", "g4"):
            use = np.array(
                [(RAM / "runs" / f"{m}_rich" / name / f"{b}.npz").exists() for b in a["anchors"]]
            )
            now, then = read("issued"), read(name)
            T = windows(a, weather(name)["temp"])
            for season, months in seasons(name).items():
                if season == "year":
                    continue
                inside, hot = np.isin(f["month"], months) & np.isfinite(T), season == "summer"
                cut = np.nanquantile(
                    np.where(inside, T, np.nan).transpose(1, 0, 2).reshape(77, -1),
                    0.95 if hot else 0.05,
                    axis=1,
                )[None, :, None]
                for group, s in SETS:
                    v = then - now
                    k = (
                        inside
                        & (cut < T if hot else cut > T)
                        & chosen(a, s, group)
                        & np.isfinite(v[..., 0])
                    )
                    rows += [
                        (m, name, season, group, p, *r, k.sum())
                        for p, r in zip(levels, intervals(v, k, f["block"], w), strict=False)
                    ]
                    wide = v[..., 2] - v[..., 0]
                    old = (now[..., 2] - now[..., 0])[k].mean()
                    rows.append(
                        (
                            m,
                            name,
                            season,
                            group,
                            np.nan,
                            *(100 * np.array(interval(wide, k, f["block"], w)) / old),
                            k.sum(),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "scenario",
            "season",
            "group",
            "level",
            "change",
            "lo",
            "hi",
            "site_days",
        ],
    )
    t.to_csv(HOME / "distribution_half.csv", index=False)
    s = t[t.group.isin(["All sites", "Acute hospitals"])].assign(level=lambda d: d.level.fillna(-1))
    print("level -1: change of the 80% range in %")
    print(
        s.pivot_table(
            index=["scenario", "season", "group", "model"],
            columns="level",
            values="change",
            sort=False,
        )
        .round(1)
        .to_string()
    )
    print(
        t[t.level.isna() & t.group.eq("All sites") & t.scenario.isin(["s2026", "s2022"])]
        .round(1)
        .to_string()
    )


def highest(a):
    s = a["split"]
    return 100 * np.nanmax(a["y"][s[0] : s[1]], 0) / a["scale"]


def highs(a, f, w):
    top, rows, check = highest(a), [], []
    now = {m: get(a, m, "issued") for m in ("large", "base")}
    for m in now:
        if now[m] is None:
            continue
        p0 = above(now[m][..., 1, :], top)
        for name in SCENARIOS:
            q = get(a, m, name)
            if q is None:
                continue
            p1 = above(q[..., 1, :], top)
            for season, kind, keep in subsets(a, f, name):
                for group, s in SETS:
                    k = keep & chosen(a, s, group) & np.isfinite(p1 - p0)
                    if k.sum() < 5:
                        continue
                    one, two, d = (interval(100 * v, k, f["block"], w) for v in (p0, p1, p1 - p0))
                    rows.append((m, name, season, kind, group, *one, *two, *d, k.sum()))
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "scenario",
            "season",
            "days",
            "group",
            "now",
            "now_lo",
            "now_hi",
            "then",
            "then_lo",
            "then_hi",
            "difference",
            "lo",
            "hi",
            "site_days",
        ],
    )
    t.to_csv(HOME / "new_highs.csv", index=False)
    print(
        t[
            t.model.eq("base")
            & t.group.isin(["All sites", "Acute hospitals", "All sites except acute with CHP"])
        ]
        .round(2)
        .to_string()
    )

    y = observed(a)[..., 1]
    m = "base" if now["large"] is None else "large"
    print("check with", m)
    p = above(now[m][..., 1, :], top)
    T = days(a, weather("realised")["temp"])
    limit = train_range(a, days)[1]
    hot = limit[None, :, None] < T
    ok = np.isfinite(y + p)
    hit = np.where(ok, y > top[None, :, None], np.nan)
    kinds = {
        "all days": ok,
        "summer": ok & np.isin(f["month"], (6, 7, 8)),
        "winter": ok & np.isin(f["month"], (12, 1, 2)),
        "hotter than estimation period": ok & hot,
    }
    for kind, keep in kinds.items():
        for group, s in SETS:
            k = keep & chosen(a, s, group)
            if k.sum() < 20:
                continue
            check.append(
                (
                    kind,
                    group,
                    k.sum(),
                    int(hit[k].sum()),
                    *interval(100 * p, k, f["block"], w),
                    *interval(100 * hit, k, f["block"], w),
                    *interval(100 * (p - hit), k, f["block"], w),
                )
            )
    for lo, hi in ((0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1)):
        k = ok & (p >= lo) & (p < hi)
        check.append(
            (
                f"probability {100 * lo:g} to {100 * hi:g}%",
                "All sites",
                k.sum(),
                int(hit[k].sum()),
                *interval(100 * p, k, f["block"], w),
                *interval(100 * hit, k, f["block"], w),
                *interval(100 * (p - hit), k, f["block"], w),
            )
        )
    c = pd.DataFrame(
        check,
        columns=[
            "days",
            "group",
            "site_days",
            "events",
            "forecast",
            "f_lo",
            "f_hi",
            "measured",
            "m_lo",
            "m_hi",
            "difference",
            "lo",
            "hi",
        ],
    )
    c.to_csv(HOME / "new_highs_check.csv", index=False)
    print(c.round(2).to_string())


def train_range(a, window):
    """Lowest and highest daily temperature of each site in the forecasts of the estimation period."""
    s = a["split"]
    clock = np.arange(int(s[0]), int(s[1]) - 351)
    b = clock[a["slot"][clock] == a["slot"][a["anchors"][0]]]
    t = window({**a, "anchors": b}, weather("issued")["temp"])
    return np.nanmin(t, (0, 2)), np.nanmax(t, (0, 2))


def tails(a, f, w):
    """Share of the readings (half-hours and daily peaks) below each quantile, on usual summer days and on days outside the range."""
    T, limit = windows(a, weather("realised")["temp"]), train_range(a, windows)[1]
    summer = np.isin(f["month"], (6, 7, 8))
    hot = limit[None, :, None] < T
    stop, rows = a["split"][-1], []
    y = np.full((len(a["anchors"]), 77, 336), np.nan, "f")
    for i, b in enumerate(a["anchors"]):
        t = np.arange(b, b + 336)
        ok = (t < stop) & (a["clock"][t.clip(max=stop - 1)] == a["clock"][b - 1])
        y[i] = np.where(
            ok[:, None] & a["ok"][b], a["y"][t.clip(max=stop - 1)] / a["scale"], np.nan
        ).T
    folders = {
        "large": RAM / "hierarchy/sites/rich",
        "timexer": RAM / "hierarchy/sites/timexer_rich",
        "lightgbm": RAM / "hierarchy/sites/lightgbm_rich",
        "chronos2": RAM / "runs/chronos2_rich/issued",
    }
    sets = {"usual": summer & ~hot & f["use"], "hot": summer & hot & f["use"]}
    pick = chosen(a, "chp", "")
    for m, folder in folders.items():
        lev = P if m != "chronos2" else np.r_[0.01, np.arange(5, 100, 5) / 100, 0.99]
        below = np.full((len(y), 77, 7, len(lev)), np.nan, "f")
        for i, b in enumerate(a["anchors"]):
            if not summer[i].any():
                continue
            with np.load(folder / f"{b}.npz") as z:
                q = z["full"] if "full" in z.files else z["q"]
            hit = np.where(
                np.isfinite(y[i])[..., None], y[i][..., None] <= np.maximum(q, 0), np.nan
            )
            below[i] = np.nanmean(hit.reshape(77, 7, 48, -1), 2)
        for kind, keep in sets.items():
            k = keep & pick & np.isfinite(below[..., 0])
            rows += [
                (m, "half-hour", kind, p, *r, k.sum())
                for p, r in zip(lev, 100 * intervals(below, k, f["block"], w), strict=False)
            ]
    Td, limit = days(a, weather("realised")["temp"]), train_range(a, days)[1]
    hot = Td > limit[None, :, None]
    obs = observed(a)
    for m in ("large", "base"):
        q = get(a, m, "issued")
        if q is None:
            continue
        for o, outcome in enumerate(OUTCOMES[:2]):
            hit = (obs[..., o, None] <= q[..., o, :]).astype(float)
            for kind, keep in {"usual": summer & ~hot, "hot": summer & hot}.items():
                k = keep & pick & np.isfinite(obs[..., o] + q[..., o, 0])
                rows += [
                    (m, f"daily {outcome}", kind, p, *r, k.sum())
                    for p, r in zip(P, 100 * intervals(hit, k, f["block"], w), strict=False)
                ]
    t = pd.DataFrame(
        rows, columns=["model", "outcome", "days", "level", "below", "lo", "hi", "site_days"]
    )
    t.to_csv(HOME / "distribution_tails.csv", index=False)
    s = t[t.level.isin([0.01, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999])]
    print(
        s.pivot_table(
            index=["model", "outcome", "days", "site_days"],
            columns="level",
            values="below",
            sort=False,
        )
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    A, W = panel(), weights()
    FR = frame(A)
    for part in sys.argv[1:] or ["shift", "half", "highs", "tails"]:
        print("==", part, flush=True)
        {"shift": shift, "half": half, "highs": highs, "tails": tails}[part](A, FR, W)
