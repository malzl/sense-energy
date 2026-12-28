"""Demand that past warming added, from the forecasts: the issued weather forecast against the same forecast without the warming since 1950-1969.

Same model, readings, calendar and issue; only the temperature forecast of the next seven days differs (past_climate.py). Positive = demand
that comes from the warming, % of the mean demand of the site.
extreme   the hottest (coldest) 5% of days of each site in the weather with the warming; all   all days of the season
share     part of the increase on the extreme days, against the other days of the same site, month and kind of day, that is gone without the warming
readings  the curves of the meter readings with the same two temperatures (no forecast)
measured  the increase that the meters show on the same days (only for the issued forecasts; it cannot be split into parts)
lower, upper, peak   the same difference for the lower and upper quantile and for the highest half-hour of the median forecast
Climate models: the difference is scaled with the warming of each model on the extreme days (lowest and highest of 12 models).

    python attribution_forecast.py          writes attribution_forecast.csv and private/attribution_sites.npz (mean of the extreme days at each site)
"""

import numpy as np
import pandas as pd
from counterfactual import table
from response import curve, frame, windows
from rich_results import MODELS, get, interval, weights
from run_rich import weather
from scenario_base import HOME, PRIVATE, four, panel
from summers import coefficients

PAIRS = [
    ("summer 2025, issued forecasts", "issued", "past", (6, 7, 8), True),
    ("summer 2025, measured warming", "issued", "pastcet", (6, 7, 8), True),
    ("summer 2026 weather", "s2026", "s2026past", (6, 7, 8), True),
    ("winter 2025 to 2026, issued forecasts", "issued", "pastw", (12, 1, 2), False),
]


def contrast(v, hot, inside, cell):
    """v minus the mean of the other days of the same site, month and kind of day."""
    ok = np.isfinite(v) & inside & ~hot
    n = np.bincount(cell[ok], minlength=cell.max() + 1)
    m = np.bincount(cell[ok], v[ok], minlength=cell.max() + 1) / np.maximum(n, 1)
    return np.where(np.isfinite(v) & (n[cell] > 0), v - m[cell], np.nan)


def main():
    a, w = panel(), weights()
    f, grp, scale = frame(a), four(a), np.asarray(a["scale"], float)
    _, d = table(a)
    valid = d["use"] & np.isfinite(d["T"]) & np.isfinite(d["y"])
    co = coefficients(a, d, grp, valid, "y", 10)
    warm = pd.read_csv(HOME / "past_warming.csv")
    groups = {
        "All sites": (grp >= 0, np.ones(77)),
        "All sites, demand-weighted": (grp >= 0, scale),
        "Without acute CHP": (grp != 1, np.ones(77)),
        "Without acute CHP, demand-weighted": (grp != 1, scale),
        "Acute": (grp < 2, np.ones(77)),
        "Other inpatient": (grp == 2, np.ones(77)),
        "Other clinical": (grp == 3, np.ones(77)),
    }
    rows, sites = [], {}
    y = 100 * np.asarray(a["y"], float) / scale
    at = (a["anchors"][:, None, None] + 48 * np.arange(7)[None, :, None] + np.arange(48)).clip(
        max=len(y)
    )
    y = np.concatenate([y, np.full((1, 77), np.nan)])[at]  # [issue, lead day, half-hour, site]
    y = np.where(np.isfinite(y).sum(2) >= 40, np.nanmean(y, 2), np.nan).transpose(0, 2, 1)
    for name, now, old, months, hot in PAIRS:
        try:
            T1, T0 = (windows(a, weather(k)["temp"]) for k in (now, old))
        except FileNotFoundError:
            continue
        inside = np.isin(f["month"], months)
        x = np.where(inside, T1, np.nan).transpose(1, 0, 2).reshape(77, -1)
        cut = np.nanquantile(x, 0.95 if hot else 0.05, axis=1)[None, :, None]
        ext = inside & (cut < T1 if hot else cut > T1)
        cell = f["site"] * 1000 + f["code"] % 1000
        read = [
            sum(
                np.einsum("isdk,k->isd", curve(T), co[g][0]) * (grp == g)[None, :, None]
                for g in range(4)
            )
            for T in (T1, T0)
        ]
        s = warm[warm.season.eq("summer" if hot else "winter")].set_index("model").change_extreme
        one = s.drop("median") / s["median"]
        if now == "issued":
            both = np.isfinite(y) & np.isfinite(
                get(a, "large", "past" if hot else "pastw")["mean"]
            )  # the issues of Chronos-3 Large
            c1 = contrast(np.where(both, y, np.nan), ext, inside & f["use"], cell)
            for g, (k, u) in groups.items():
                keep = ext & k[None, :, None] & np.isfinite(c1)
                rows.append(
                    (
                        name,
                        "measured",
                        g,
                        "extreme",
                        "increase",
                        *interval(c1 * (u / u[k].mean())[None, :, None], keep, f["block"], w),
                        np.nan,
                        np.nan,
                        np.nan,
                        int(keep.any((1, 2)).sum()),
                    )
                )
        for m in [*MODELS, "readings"]:
            if m == "readings":
                p1, p0, more = *read, {}
            else:
                g1, g0 = get(a, m, now), get(a, m, old)
                if g1 is None or g0 is None:
                    continue
                p1, p0, more = (
                    g1["mean"],
                    g0["mean"],
                    {
                        n: g1[k] - g0[k]
                        for n, k in (("lower", "low"), ("upper", "high"), ("peak", "peak"))
                    },
                )
            both = np.isfinite(p1) & np.isfinite(p0)
            with np.errstate(invalid="ignore", divide="ignore"):
                sites[f"{m}|{name}"] = np.nansum(np.where(both & ext, p1 - p0, 0), (0, 2)) / (
                    both & ext
                ).sum((0, 2))
            c1, c0 = (
                contrast(np.where(both, v, np.nan), ext, inside & f["use"], cell) for v in (p1, p0)
            )
            for g, (k, u) in groups.items():
                q = (u / u[k].mean())[None, :, None]
                for days, keep in (("extreme", both & ext), ("all", both & inside)):
                    keep = keep & k[None, :, None]
                    if not keep.any():
                        continue
                    n = int(keep.any((1, 2)).sum())
                    v = interval((p1 - p0) * q, keep, f["block"], w)
                    rows.append(
                        (
                            name,
                            m,
                            g,
                            days,
                            "median",
                            *v,
                            v[0] * one.min(),
                            v[0] * one.max(),
                            v[0] / 100 * scale[k].mean() * k.sum() / 1000,
                            n,
                        )
                    )
                    for k2, e in more.items():
                        rows.append(
                            (
                                name,
                                m,
                                g,
                                days,
                                k2,
                                *interval(e * q, keep, f["block"], w),
                                np.nan,
                                np.nan,
                                np.nan,
                                n,
                            )
                        )
                keep = ext & k[None, :, None] & np.isfinite(c1) & np.isfinite(c0)
                if keep.any():
                    at, blocks = f["block"], w.shape[1]
                    at = np.broadcast_to(
                        at if at.ndim == 3 else at.reshape(len(at), -1)[:, 0][:, None, None],
                        keep.shape,
                    )[keep]
                    S = [np.bincount(at, (c * q)[keep], blocks) for c in (c1, c0)]
                    b = 100 * (1 - (w @ S[1]) / (w @ S[0]))
                    few = len(np.unique(at)) < 4
                    rows.append(
                        (
                            name,
                            m,
                            g,
                            "extreme",
                            "share",
                            100 * (1 - S[1].sum() / S[0].sum()),
                            *((np.nan, np.nan) if few else np.percentile(b, [2.5, 97.5])),
                            np.nan,
                            np.nan,
                            np.nan,
                            int(keep.any((1, 2)).sum()),
                        )
                    )
                    rows.append(
                        (
                            name,
                            m,
                            g,
                            "extreme",
                            "increase",
                            *interval(c1 * q, keep, f["block"], w),
                            np.nan,
                            np.nan,
                            np.nan,
                            int(keep.any((1, 2)).sum()),
                        )
                    )
        print(
            name,
            "warming on the extreme days",
            (T1 - T0)[ext].mean().round(2),
            "on all days",
            (T1 - T0)[inside].mean().round(2),
        )
    t = pd.DataFrame(
        rows,
        columns=[
            "case",
            "model",
            "group",
            "days",
            "outcome",
            "change",
            "lo",
            "hi",
            "climate_low",
            "climate_high",
            "mw",
            "issues",
        ],
    )
    t.to_csv(HOME / "attribution_forecast.csv", index=False)
    np.savez(PRIVATE / "attribution_sites.npz", group=grp, **sites)
    pd.set_option("display.width", 230, "display.max_rows", 300)
    k = t[
        t.group.isin(["All sites", "All sites, demand-weighted", "Without acute CHP", "Acute"])
        & t.days.eq("extreme")
    ].assign(
        v=lambda q: [
            f"{x:.1f} [{lo:.1f},{hi:.1f}] n{n}"
            for x, lo, hi, n in zip(q.change, q.lo, q.hi, q.issues, strict=False)
        ]
    )
    print(
        k.pivot(index=["case", "group", "days", "outcome"], columns="model", values="v").to_string()
    )


if __name__ == "__main__":
    main()
