"""Independent, exploratory check of saved extreme-weather runs, 28 December 2026.

Run with the research virtual environment while the local scenario cache is mounted.
Writes only group summaries beside this script. Does not launch models or change source tables.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(
    parent for parent in HERE.parents if (parent / "code/scripts/hospital_extremes").is_dir()
)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "code/scripts/hospital_extremes"))

from outside_range import median_site, weights  # noqa: E402
from response import frame, observed, windows  # noqa: E402
from scenario_base import RAM, four, panel  # noqa: E402

MODELS = ["large", "base", "regression", "lightgbm", "chronos2", "timexer"]
SEASONS = {"s2026": (6, 7, 8), "s2022": (6, 7, 8), "w2010": (12, 1, 2), "c2018": (2, 3)}


def field(name):
    with np.load(RAM / "rich" / f"{name}.npz") as src:
        return src["temp"]


def load(model, name):
    with np.load(RAM / "collected" / f"{model}_rich_{name}.npz") as src:
        return src["mean"].astype(float)


def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False, float_format="%.6f")


def unique_rows(mask, code):
    # Keep one eligible copy of each site and target window. Use only for observed quantities.
    out = np.zeros_like(mask)
    _, keep = np.unique(code[mask], return_index=True)
    out.flat[np.flatnonzero(mask)[keep]] = True
    return out


def validation(a, f, dates):
    first, end = a["split"][:2]
    b = np.arange(first, end - 336)
    est = b[a["slot"][b] == a["slot"][a["anchors"][0]]]
    issued = field("issued")
    hist = windows(dict(a, anchors=est), issued)
    obs_temp = windows(a, field("realised"))
    fc_temp = windows(a, issued)
    y = observed(a)[0]
    v = load("large", "issued") - y
    assert np.isfinite(v).sum() == np.isfinite(y).sum()
    key = f["site"] * (dates.max() + 1) + dates[:, None, :]
    block = np.broadcast_to((dates[:, None, :] - dates.min()) // 14, y.shape)
    target = np.broadcast_to(dates[:, None, :], y.shape)
    cell = f["site"] * 4 + f["code"] % 10
    k = np.isfinite(y) & f["use"] & (four(a) != 1)[None, :, None]
    counts, tails = [], []
    for season, months, summer in [("summer", [6, 7, 8], True), ("winter", [12, 1, 2], False)]:
        limit = (np.nanmax if summer else np.nanmin)(hist, (0, 2))[None, :, None]
        inside = np.isin(f["month"], months)
        hot = (obs_temp > limit) if summer else (obs_temp < limit)
        take = k & inside & hot
        rest = k & inside & ~hot
        distinct = unique_rows(take, key)
        ids = np.unique(target[take])
        strict = distinct.sum((0, 2)) >= 3
        revised = take & strict[None, :, None]
        row = dict(
            season=season,
            original_rows=take.sum(),
            site_days=distinct.sum(),
            dates=len(ids),
            spells=(np.diff(ids) > 1).sum() + 1,
            original_sites=(take.sum((0, 2)) >= 3).sum(),
            sites_3_days=strict.sum(),
            distinct_days_retained=distinct[:, strict].sum(),
        )
        for label, x, r, cold, blocks in [
            ("original", y, take, rest, f["block"]),
            ("original_miss", v, take, rest, f["block"]),
            ("distinct", y, distinct, unique_rows(rest, key), block),
            ("eligible_miss", v, revised, rest, block),
        ]:
            if label in ("distinct", "eligible_miss") and not strict.any():
                continue
            mean, low, high, n = median_site(
                x, r, cold, cell, blocks, weights(blocks=int(blocks.max()) + 1)
            )
            row.update({label: mean, label + "_sites": n, label + "_lo": low, label + "_hi": high})
        counts.append(row)
        if not summer:
            continue
        # Same non-CHP-acute exclusion as full_distribution.tails. Use all valid half-hours.
        level = [0.5, 0.9, 0.99]
        below = np.full(y.shape + (len(level),), np.nan)
        for i in np.flatnonzero(inside.any((1, 2))):
            b = a["anchors"][i]
            with np.load(RAM / "hierarchy/sites/rich" / f"{b}.npz") as src:
                j = [np.argmin(abs(src["p"] - p)) for p in level]
                np.testing.assert_allclose(src["p"][j], level)
                q = np.maximum(0, src["q"][:, :, j])
            z = (a["y"][b : b + 336] / a["scale"]).T
            valid = np.isfinite(z) & a["ok"][b, :, None]
            used = valid.reshape(77, 7, 48).sum(2)
            inside_q = (valid[..., None] & (z[..., None] <= q)).reshape(77, 7, 48, -1).sum(2)
            below[i] = inside_q / np.where(used == 0, np.nan, used)[..., None]
        valid = f["use"] & inside & (four(a) != 1)[None, :, None] & np.isfinite(below[..., 0])
        for label, hot_flag in [("realised", hot), ("forecast", fc_temp > limit)]:
            for period, group in [
                ("all", np.ones_like(inside)),
                ("1-2", f["lead"] < 2),
                ("3-7", f["lead"] >= 2),
            ]:
                mask = valid & hot_flag & group
                tails.append(
                    dict(
                        selection=label,
                        leads=period,
                        forecast_windows=mask.sum(),
                        site_days=np.unique(key[mask]).size,
                        dates=np.unique(target[mask]).size,
                        **{
                            f"above_{p:g}": 100 * (1 - h)
                            for p, h in zip(level, below[mask].mean(0), strict=True)
                        },
                    )
                )
    save("validation", counts)
    save("tail_check", tails)


def scenarios(a, f, dates):
    out = []
    g, trust, scale = four(a), a["trust"], a["scale"]
    # Fixed cohort for the sensitivity restricted to sites with usable recent readings.
    eligible = a["ok"][a["anchors"]]
    all_sites = np.ones(77, bool)
    for name, months in SEASONS.items():
        t = windows(a, field(name)).mean(1)
        inside = np.isin(f["month"][:, 0], months)
        values = {m: load(m, name) - load(m, "issued") for m in MODELS}
        common = np.logical_and.reduce([np.isfinite(x).all(1) for x in values.values()])
        for mode, count in [("main", 5), ("three", 3), ("ten", 10), ("ordinary", 5)]:
            candidates = inside & (f["use"][:, 0] if mode == "ordinary" else True)
            # Rank unique target dates by equal-site mean temperature, before looking at demand.
            t_date = pd.Series(t[candidates], index=dates[candidates]).groupby(level=0).mean()
            ids = t_date.sort_values(ascending=not name.startswith("s")).head(count).index
            match = common & np.isin(dates, ids)
            targets = np.unique(dates[match])
            cohorts = {
                "all": all_sites,
                "without_acute_CHP": g != 1,
                "eligible": eligible[match.any(1)].all(0),
            }
            for m, diff in values.items():
                # Mean over available leads on a date, then equal weight for each covered date.
                x = np.stack(
                    [diff.transpose(0, 2, 1)[match & (dates == d)].mean(0) for d in targets]
                )
                v = x.mean(0)
                for group, k in cohorts.items():

                    def weighted(u, vector=v):
                        return np.average(vector[u], weights=scale[u])

                    leave = [weighted(k & (trust != h)) for h in np.unique(trust[k])]
                    out.append(
                        dict(
                            event=name,
                            selection=mode,
                            model=m,
                            group=group,
                            n=k.sum(),
                            requested=count,
                            dates=len(targets),
                            pairs=match.sum(),
                            spells=1 + (np.diff(targets) > 1).sum(),
                            equal=v[k].mean(),
                            weighted=weighted(k),
                            mw=np.sum(v[k] * scale[k]) * 2e-5,
                            leave_trust_min=min(leave),
                            leave_trust_max=max(leave),
                        )
                    )
    save("common_dates", out)


def matched(a, f, dates):
    """Retrospective check. Compare actual daily averages, restricted to first lead windows."""
    y = observed(a)[0][:, :, 0]
    forecasts = load("large", "issued")[:, :, 0]
    t = windows(a, field("realised"))[:, :, 0].mean(1)
    group = f["code"][:, 0, 0]
    ordinary = f["use"][:, 0, 0]
    rows = []
    for count in (5, 3, 10):
        seasons = {}
        for season, months in (("summer", (6, 7, 8)), ("winter", (12, 1, 2))):
            mask = ordinary & np.isin(f["month"][:, 0, 0], months)
            select = np.flatnonzero(mask)
            top = select[np.argsort(t[select] * (-1 if season == "summer" else 1))[:count]]
            keep = mask.copy()
            keep[top] = False
            changes = []
            for i in top:
                ref = keep & (group == group[i])
                ok = ref[:, None] & np.isfinite(y)
                n = ok.sum(0)
                changes.append(
                    [
                        x[i] - np.where(ok, x, 0).sum(0) / np.where(n >= 2, n, np.nan)
                        for x in (y, forecasts)
                    ]
                )
            seasons[season] = (np.mean(changes, 0), len(np.unique(dates[top, 0])))
        k = np.logical_and.reduce([np.isfinite(x[0]) for x, _ in seasons.values()])
        for name, take in (("all", k), ("without_acute_CHP", k & (four(a) != 1))):
            if not take.any():
                continue
            for season, (arr, n) in seasons.items():
                for label, x in zip(("observed", "issued_day_one"), arr, strict=True):
                    w = a["scale"]
                    rows.append(
                        dict(
                            selection=count,
                            group=name,
                            n=take.sum(),
                            acute_CHP=(take & (four(a) == 1)).sum(),
                            weight_share=w[take].sum() / w.sum(),
                            season=season,
                            dates=n,
                            source=label,
                            equal=x[take].mean(),
                            weighted=np.average(x[take], weights=w[take]),
                        )
                    )
    save("observed_contrasts", rows)


if __name__ == "__main__":
    a = panel()
    f = frame(a)
    dates = a["anchors"][:, None] // 48 + np.arange(7)[None, :] + 1
    validation(a, f, dates)
    scenarios(a, f, dates)
    matched(a, f, dates)
