"""Can we trust the upper quantiles on hot and cold days? Test period, half-hourly forecasts, lead days 1 to 7.

Days are chosen in two ways: with the temperature forecast of the issue (known in time) or with the realised temperature (known later).
usual      other days of the season; extreme  the hottest (coldest) 5% of days of the season at the site; record  beyond every day-ahead
forecast of the estimation period at the site.
above_p    share of readings above the p% quantile (nominal 10, 5 and 1%); gap_99  mean excess above the 99% quantile, % of mean demand
tw         threshold-weighted CRPS: only the part above the 95th percentile of the readings of the site in the estimation period
Acute hospitals with CHP are left out, as in the earlier check. Intervals: fortnights of issues. "dates" counts separate target days.
fix        extra margin on the 99% quantile, learned on the other spells and the other trusts (days chosen with the forecast)

    python tail_quality.py          writes tail_quality.csv, tail_margin.csv
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from response import frame, windows
from rich_results import interval, weights
from run_rich import weather
from scenario_base import HOME, RAM, four, panel

MODELS = {
    "large": "rich",
    "lightgbm": "lightgbm_rich",
    "timexer": "timexer_rich",
    "base": "basetemperature",
    "chronos2": "chronos2temperature",
}
LEVELS = (0.9, 0.95, 0.99)
A = {}


def one(job):
    model, i = job
    a, b = A["a"], int(A["a"]["anchors"][i])
    with np.load(RAM / "hierarchy/sites" / MODELS[model] / f"{b}.npz") as z:
        p, q = z["p"].astype(float), np.maximum(z["q"].astype(float), 0)
    t = np.arange(b, b + 336)
    ok = (t < a["split"][-1]) & (a["clock"][t.clip(max=len(a["clock"]) - 1)] == a["clock"][b - 1])
    y = np.where(
        ok[:, None] & a["ok"][b], a["y"][t.clip(max=a["split"][-1] - 1)] / a["scale"], np.nan
    ).T
    n = np.isfinite(y).reshape(77, 7, 48).sum(-1)
    mean = lambda x: np.where(  # noqa: E731
        n > 0,
        np.nansum(np.where(np.isfinite(y), x, 0).reshape(77, 7, 48), -1) / np.maximum(n, 1),
        np.nan,
    )  # noqa: E731
    out = []
    for level in LEVELS:
        k = np.abs(p - level).argmin()
        out.append(
            100 * mean(y > q[:, :, k]) if abs(p[k] - level) < 0.002 else np.full((77, 7), np.nan)
        )
    k = np.abs(p - 0.99).argmin()
    fine = abs(p[k] - 0.99) < 0.002
    out.append(100 * mean(np.maximum(y - q[:, :, k], 0)) if fine else np.full((77, 7), np.nan))
    # Quantile form of the CRPS after both forecast and reading are cut at the threshold from below.
    c = A["cut"][:, None]
    w = np.diff(np.r_[0, (p[1:] + p[:-1]) / 2, 1])
    e = np.maximum(y, c)[..., None] - np.maximum(q, c[..., None])
    out.append(100 * mean((2 * np.maximum(p * e, (p - 1) * e)) @ w))
    # Distance of the readings to the 99% quantile, for the margin (highest value of the day).
    d = (y - q[:, :, k]).reshape(77, 7, 48)
    share = np.array([0.5, 0.9, 0.95, 0.98, 0.99, 1.0])
    with np.errstate(invalid="ignore"):
        top = (
            100 * np.nanquantile(np.where(np.isfinite(d), d, np.nan), share, axis=-1)
            if fine
            else np.full((6, 77, 7), np.nan)
        )
    return np.stack(out), top


def main():
    a, w = panel(), weights()
    f, grp = frame(a), four(a)
    s = a["split"]
    A["a"], A["cut"] = a, np.nanpercentile(a["y"][s[0] : s[1]] / a["scale"], 95, axis=0)
    T0 = weather("issued")["temp"]
    hist = np.arange(s[0], s[1] - 336)
    H = windows(dict(a, anchors=hist[a["slot"][hist] == a["slot"][a["anchors"][0]]]), T0)
    T = {"forecast": windows(a, T0), "realised": windows(a, weather("realised")["temp"])}
    date = a["anchors"][:, None, None] // 48 + 1 + f["lead"]
    n, rows, margin = len(a["anchors"]), [], []
    for model in MODELS:
        with ProcessPoolExecutor(12) as pool:
            got = list(pool.map(one, [(model, i) for i in range(n)], chunksize=8))
        v = np.stack([g[0] for g in got], 1)  # [measure, issue, site, lead]
        names = ["above_90", "above_95", "above_99", "gap_99", "tw"]
        base = f["use"] & np.isfinite(v[4]) & (grp != 1)[None, :, None]
        for season, months, hot in (("summer", (6, 7, 8), True), ("winter", (12, 1, 2), False)):
            inside = np.isin(f["month"], months)
            limit = (np.nanmax(H, (0, 2)) if hot else np.nanmin(H, (0, 2)))[None, :, None]
            for how, t in T.items():
                x = np.where(inside, t, np.nan).transpose(1, 0, 2).reshape(77, -1)
                cut = np.nanquantile(x, 0.95 if hot else 0.05, axis=1)[None, :, None]
                extreme = inside & (t > cut if hot else t < cut)
                sets = {
                    "usual": inside & ~extreme,
                    "extreme": extreme,
                    "record": inside & (t > limit if hot else t < limit),
                }
                for days, k in sets.items():
                    for leads, m in (
                        ("1-7", True),
                        ("1-2", f["lead"] < 2),
                        ("3-7", f["lead"] >= 2),
                    ):
                        ok = base & k & m
                        if ok.sum() < 20:
                            continue
                        for i, name in enumerate(names):
                            keep = ok & np.isfinite(v[i])
                            if keep.any():
                                rows.append(
                                    (
                                        model,
                                        season,
                                        how,
                                        days,
                                        leads,
                                        name,
                                        *interval(v[i], keep, f["block"], w),
                                        int(keep.sum()),
                                        len(np.unique(date[keep])),
                                    )
                                )
        if model in ("large", "lightgbm", "timexer"):
            margin += fix(a, f, grp, date, T["forecast"], np.stack([g[1] for g in got], 1), model)
        print(model, "done", flush=True)
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "season",
            "chosen_by",
            "days",
            "leads",
            "measure",
            "value",
            "lo",
            "hi",
            "windows",
            "dates",
        ],
    )
    t.to_csv(HOME / "tail_quality.csv", index=False)
    pd.set_option("display.width", 230)
    k = t[t.leads.eq("1-7") & t.measure.isin(["above_90", "above_99", "gap_99", "tw"])].assign(
        v=lambda d: [
            f"{x:.2f} [{lo:.2f},{h:.2f}] {n}d"
            for x, lo, h, n in zip(d.value, d.lo, d.hi, d.dates, strict=False)
        ]
    )
    print(
        k.pivot(
            index=["season", "measure", "chosen_by", "days"], columns="model", values="v"
        ).to_string()
    )
    m = pd.DataFrame(
        margin,
        columns=[
            "model",
            "season",
            "spells",
            "trusts",
            "share_days_above_before",
            "share_days_above_after",
            "margin_median",
        ],
    )
    m.to_csv(HOME / "tail_margin.csv", index=False)
    print(m.round(2).to_string())


def fix(a, f, grp, date, T, top, model):
    """A margin on the 99% quantile so that at most half an hour a day (2%) lies above it on 90% of days; tested on other spells and trusts."""
    rows = []
    trust = pd.factorize(a["trust"])[0]
    for season, months, hot in (("summer", (6, 7, 8), True), ("winter", (12, 1, 2), False)):
        inside = (
            np.isin(f["month"], months) & f["use"] & (grp != 1)[None, :, None] & np.isfinite(top[3])
        )
        x = np.where(np.isin(f["month"], months), T, np.nan).transpose(1, 0, 2).reshape(77, -1)
        cut = np.nanquantile(x, 0.95 if hot else 0.05, axis=1)[None, :, None]
        ok = inside & (cut < T if hot else cut > T)
        d, days = top[3], np.unique(date[ok])  # 98% point of the distances of the day
        spell = np.cumsum(np.r_[0, np.diff(days) > 2])
        which = dict(zip(days, spell, strict=False))
        sp = np.vectorize(lambda z: which.get(z, -1))(date)  # noqa: B023
        tr = np.broadcast_to(trust[None, :, None], d.shape)
        after, used = np.full(d.shape, np.nan), []
        for s in np.unique(spell):
            for c in np.unique(tr[ok]):
                test = ok & (sp == s) & (tr == c)
                train = ok & (sp != s) & (tr != c)
                if test.any() and train.sum() > 30:
                    g = max(np.quantile(d[train], 0.9), 0)
                    after[test] = d[test] > g
                    used.append(g)
        rows.append(
            (
                model,
                season,
                len(np.unique(spell)),
                len(np.unique(tr[ok])),
                100 * (d[ok] > 0).mean(),
                100 * np.nanmean(after[ok]),
                np.median(used) if used else np.nan,
            )
        )
    return rows


if __name__ == "__main__":
    main()
