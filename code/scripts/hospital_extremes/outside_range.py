"""How far extreme weather lies outside the weather of the estimation period, and how the models did there in the test period.

Range: lowest and highest 24-hour mean temperature of a site in all forecasts issued at 16:30 in the estimation period, all lead
days. Exploratory: written on 27 December 2026 after the changes in the extreme events had been seen, to judge which model can
be trusted beyond the range.

Check: forecast minus measured demand (% of the mean demand of the site) on test days outside the range, minus the same
difference on the other days of the season. Zero = the model follows the extra demand; negative = it predicts too little.
"Measured rise" is measured demand on the same days minus the other days of the season, same site and kind of day.

The mean over site-days depends on a few hospitals with combined heat and power (CHP), where an outage raises the demand on the
grid. The report therefore uses the median site, without acute hospitals with CHP (outside_sites.csv).

Correction of 28 December 2026: a site counts when it has at least three separate DATES outside the range. Before, up to seven
forecasts of the same date counted as seven days, so that sites with one hot date passed. outside_sites.csv also gives the number
of dates and of episodes (dates with gaps of at most two days); no interval is given for fewer than four episodes.

    python outside_range.py        writes outside_range.csv, outside_check.csv and outside_sites.csv
"""

import numpy as np
import pandas as pd
from response import frame, observed, windows
from rich_results import FEWEST, MODELS, MONTHS, get, weights
from run_rich import weather
from scenario_base import GROUPS, HOME, panel

SEASONS = {"summer": (6, 7, 8), "winter": (12, 1, 2)}


def difference(v, hot, rest, cell, block, w):
    """Mean of v on the hot days minus the mean of the same site and kind of day on the rest, with its interval over fortnights."""
    b, c = w.shape[1], cell.max() + 1
    at = cell * b + block
    n1, s1, n0, s0 = (
        np.bincount(at[k], x, c * b).reshape(c, b)
        for k, x in ((hot, None), (hot, v[hot]), (rest, None), (rest, v[rest]))
    )
    both = (n1.sum(1) > 0) & (n0.sum(1) > 0)  # cells with hot and with other days
    n1, s1, n0, s0 = n1[both], s1[both], n0[both], s0[both]

    def estimate(u):
        level = (s0 @ u) / np.maximum(n0 @ u, 1e-9)
        return ((s1 @ u) - (n1 @ u) * level).sum(0) / np.maximum((n1 @ u).sum(0), 1e-9)

    one = estimate(np.ones((b, 1)))[0]
    if (n1.sum(0) > 0).sum() < FEWEST:
        return one, np.nan, np.nan
    return one, *np.percentile(estimate(w.T), [2.5, 97.5])


def episodes(days):
    """Number of runs of dates, with gaps of at most two days inside a run."""
    days = np.unique(days)
    return int((np.diff(days) > 3).sum() + 1) if len(days) else 0


def median_site(v, hot, rest, cell, block, w, date):
    """The same difference for each site with at least three separate hot dates, then the median over sites, with its interval."""
    b, c = w.shape[1], 77 * 4
    at = cell * b + block
    n1, s1, n0, s0 = (
        np.bincount(at[k], x, c * b).reshape(c, b)
        for k, x in ((hot, None), (hot, v[hot]), (rest, None), (rest, v[rest]))
    )
    both = ((n1.sum(1) > 0) & (n0.sum(1) > 0))[:, None]
    n1, s1 = n1 * both, s1 * both
    pair = np.unique(
        np.stack([(cell // 4)[hot], date[hot]]), axis=1
    )  # site and target date, each once
    enough = (np.bincount(pair[0], minlength=77) >= 3) & (n1.sum(1).reshape(77, 4).sum(1) > 0)
    if not enough.any():
        return np.nan, np.nan, np.nan, 0

    def estimate(u):
        level = (s0 @ u) / np.maximum(n0 @ u, 1e-9)
        top = ((s1 @ u) - (n1 @ u) * level).reshape(77, 4, -1).sum(1)[enough]
        return np.median(top / (n1 @ u).reshape(77, 4, -1).sum(1)[enough], axis=0)

    few = (n1.sum(0) > 0).sum() < FEWEST or episodes(date[hot]) < FEWEST
    return (
        estimate(np.ones((b, 1)))[0],
        *((np.nan, np.nan) if few else np.percentile(estimate(w.T), [2.5, 97.5])),
        int(enough.sum()),
    )


def main():
    a, w = panel(), weights()
    f, g3, issued = frame(a), a["service"], weather("issued")["temp"]
    first = a["anchors"][0]
    s = a["split"]
    clock = np.arange(int(s[0]), int(s[1]) - 336)
    train = clock[(a["slot"][clock] == a["slot"][first])]
    t = windows({**a, "anchors": train}, issued)
    low, high = np.nanmin(t, (0, 2)), np.nanmax(t, (0, 2))
    print(
        "estimation issues",
        len(train),
        "range, mean of sites",
        low.mean().round(1),
        high.mean().round(1),
    )

    rows = []
    for name in (
        "issued",
        "realised",
        "s2022",
        "s2026",
        "w2010",
        "c2018",
        "g2",
        "g3",
        "g4",
        "s2026g4",
        "w2010g4",
    ):
        T = windows(a, weather(name)["temp"])
        for season in ("summer", "winter"):
            event = name[0] if name[1:2] in ("1", "2") and name[0] in MONTHS else ""
            if event and (event == "s") != (season == "summer"):
                continue
            inside = np.isin(f["month"], MONTHS[event] if event else SEASONS[season]) & np.isfinite(
                T
            )
            x = np.where(inside, T, np.nan).transpose(1, 0, 2).reshape(77, -1)
            hot = season == "summer"
            cut = np.nanquantile(x, 0.95 if hot else 0.05, axis=1)[None, :, None]
            ext = inside & (cut < T if hot else cut > T)
            by = T - high[None, :, None] if hot else low[None, :, None] - T
            rows.append(
                (
                    name,
                    season,
                    T[ext].mean(),
                    100 * (by[ext] > 0).mean(),
                    100 * (by[inside] > 0).mean(),
                    by[ext].mean(),
                )
            )
    r = pd.DataFrame(
        rows,
        columns=["scenario", "season", "temperature", "outside_extreme", "outside_all", "beyond"],
    )
    r.to_csv(HOME / "outside_range.csv", index=False)
    print(r.round(1).to_string())

    y = observed(a)[0]
    cell = f["site"] * 4 + f["code"] % 10  # site and kind of day
    T = windows(a, weather("realised")["temp"])
    rows = []
    for season, months in SEASONS.items():
        inside = np.isin(f["month"], months)
        out = inside & (high[None, :, None] < T if season == "summer" else low[None, :, None] > T)
        for name in ("issued", "realised"):
            for m in MODELS:
                z = get(a, m, name)
                if z is None:
                    continue
                v = z["mean"] - y
                ok = np.isfinite(v) & f["use"]
                for g in (-1, 0, 1, 2):
                    k = ok & ((g3 == g)[None, :, None] | (g < 0))
                    hot, rest = k & out, k & inside & ~out
                    if hot.sum() < 20:
                        continue
                    rise = difference(y, hot, rest, cell, f["block"], w)
                    rows.append(
                        (
                            season,
                            name,
                            m,
                            "All sites" if g < 0 else GROUPS[g],
                            *difference(v, hot, rest, cell, f["block"], w),
                            *rise,
                            hot.sum(),
                            hot.any((1, 2)).sum(),
                            np.unique(f["block"][hot]).size,
                            k.any((1, 2)).sum(),
                        )
                    )
    c = pd.DataFrame(
        rows,
        columns=[
            "season",
            "weather",
            "model",
            "group",
            "miss",
            "lo",
            "hi",
            "rise",
            "rise_lo",
            "rise_hi",
            "site_days",
            "issues_hot",
            "fortnights",
            "issues",
        ],
    )
    c.to_csv(HOME / "outside_check.csv", index=False)

    chp = np.asarray(a["chp"]).astype(bool) & (g3 == 0)
    date = np.broadcast_to(a["anchors"][:, None, None] // 48 + 1 + f["lead"], y.shape)
    rows = []
    for season, months in SEASONS.items():
        inside = np.isin(f["month"], months)
        out = inside & (high[None, :, None] < T if season == "summer" else low[None, :, None] > T)
        for name in ("issued", "realised"):
            have = {m: get(a, m, name) for m in MODELS}
            for m, z in {"measured": None, **have}.items():
                if m != "measured" and (
                    z is None or np.isfinite(z["mean"]).any((1, 2)).sum() < len(y)
                ):
                    continue  # all issues or nothing, so that all rows describe the same days
                v = y if z is None else z["mean"] - y
                k = np.isfinite(v) & f["use"] & ~chp[None, :, None]
                rows.append(
                    (
                        season,
                        name,
                        m,
                        *median_site(v, k & out, k & inside & ~out, cell, f["block"], w, date),
                        (k & out).sum(),
                        (k & out).any((1, 2)).sum(),
                        np.unique(date[k & out]).size,
                        episodes(date[k & out]),
                    )
                )
    d = pd.DataFrame(
        rows,
        columns=[
            "season",
            "weather",
            "model",
            "difference",
            "lo",
            "hi",
            "sites",
            "windows",
            "issues_hot",
            "dates",
            "episodes",
        ],
    )
    d.to_csv(HOME / "outside_sites.csv", index=False)
    print(d.round(2).to_string())


if __name__ == "__main__":
    main()
