"""Paired evaluation of the same original half-hour import targets across issue dates."""

import sys

import numpy as np
import pandas as pd
from design import DATES, load, positions
from horizon_design import LEADS, TZ, at_lead, path_for
from score import measures
from uncertainty import prob_stats

from sense_energy.data.strikes import strike_days

FAMILIES = [
    "chronos2_load",
    "chronos2_calendar",
    "t0gamma_load",
    "timestral_load",
    "weekly_persistence",
    "seasonal_ema",
    "seasonal_sarima",
    "weekly_analog",
    "lgb_q_load",
    "lgb_q_calendar",
    "lgb_q_weather",
    "lgb_q_mobility",
]


def model_grid(out, model, lead, test_size):
    q = np.load(path_for(out, model, lead), mmap_mode="r")
    if q.shape != (test_size, 50, 13):
        raise ValueError(f"Wrong forecast shape for {model} at day {lead}: {q.shape}")
    return q


def run(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    t, valid = positions(test)
    raw = a["y"][t, test.j.to_numpy()[:, None]]
    valid &= np.isfinite(raw)
    origin = {h: at_lead(test, a, h) for h in LEADS}
    assert origin[1].eligible.all() and origin[1].issue.equals(test.issue)
    common = np.logical_and.reduce([d.eligible.to_numpy() for d in origin.values()])
    mask = valid & common[:, None]
    row, column = np.where(mask)
    f = test.iloc[row].reset_index(drop=True)
    y = raw[mask].astype("float64")
    j = f.j.to_numpy()
    days = f.day.to_numpy()
    target = pd.to_datetime(a["utc"][t[mask]], unit="ns", utc=True)
    clock = target.tz_convert(TZ)
    dates = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    trained = (dates >= DATES[study][0]) & (dates <= DATES[study][1])
    scale = np.nanmean(a["y"][trained], axis=0, dtype="float64")
    peak_cut = np.nanquantile(a["y"][trained], 0.9, axis=0)
    roster = pd.read_csv(out / "roster.csv")
    f["plant"] = f.site.map(roster.set_index("site").plant)
    s = f.scheduled.to_numpy()
    selections = {
        "scheduled": s,
        "night 00–06": s & (clock.hour < 6),
        "morning 06–12": s & (clock.hour >= 6) & (clock.hour < 12),
        "afternoon 12–18": s & (clock.hour >= 12) & (clock.hour < 18),
        "evening 18–24": s & (clock.hour >= 18),
        "weekend": s & (f.day.dt.dayofweek >= 5),
        "weekday": s & (f.day.dt.dayofweek < 5),
        "bank holiday (event dates)": f.holiday,
        "heatwave (event dates)": f.heatwave,
        "cold spell (event dates)": f.cold_spell,
        "doctor strike (sampled dates)": f.day.isin(strike_days().date),
        "local maximum ≥28°C (sampled dates)": f.t_max >= 28,
        "local mean ≤2°C (sampled dates)": f.t_mean <= 2,
        "high site import": s & (y > peak_cut[j]),
    }
    for season, months in {
        "winter": [12, 1, 2],
        "spring": [3, 4, 5],
        "summer": [6, 7, 8],
        "autumn": [9, 10, 11],
    }.items():
        selections[season] = s & f.day.dt.month.isin(months)
    for plant in f.plant.unique():
        selections[plant] = s & f.plant.eq(plant)
    if study == "mobility":
        quant = k[k.split.eq("train")].groupby("site").log_visits.quantile(0.9)
        selections["high footfall"] = s & f.log_visits.gt(f.site.map(quant))
    subsets = {g: np.flatnonzero(z) for g, z in selections.items() if np.any(z)}
    is_sched = subsets["scheduled"]
    scale_site = scale[j]
    denom = np.bincount(j[is_sched], weights=y[is_sched], minlength=len(roster))
    # Resample common 14-day blocks of target dates across the whole site panel.
    _, block = np.unique((f.day[s] - f.day[s].min()).dt.days.to_numpy() // 14, return_inverse=True)
    nb = block.max() + 1
    ns = len(roster)
    cell = block * ns + j[s]

    def per_block(values):
        return np.bincount(cell, weights=values, minlength=nb * ns).reshape(nb, ns)

    target_blocks = per_block(y[s])
    counts = np.random.default_rng(413).multinomial(nb, np.full(nb, 1 / nb), size=999)
    bootstrap_y = counts @ target_blocks
    active_sites = denom > 0
    complete_draws = (bootstrap_y[:, active_sites] > 0).all(axis=1)
    rows = []
    store = {}
    per_site = []
    support = []
    for h in LEADS:
        earlier = origin[h]
        issue = pd.DatetimeIndex(earlier.issue.iloc[row]).as_unit("ns")
        lead_hours = (target.as_unit("ns").asi8 - issue.asi8) / 3_600_000_000_000
        full = valid & earlier.eligible.to_numpy()[:, None] & test.scheduled.to_numpy()[:, None]
        support.append(
            dict(
                lead=h,
                eligible_intervals=int(full.sum()),
                matched_intervals=s.sum(),
                eligible_site_days=int(full.any(axis=1).sum()),
                matched_site_days=len(np.unique(row[s])),
                scheduled_dates=f.day[s].nunique(),
                min_hours=np.min(lead_hours[s]),
                max_hours=np.max(lead_hours[s]),
            )
        )
        for model in FAMILIES:
            if model == "lgb_q_weather" and h > 2:
                continue
            if model == "lgb_q_mobility" and study != "mobility":
                continue
            q = model_grid(out, model, h, len(test))[mask]
            if not np.isfinite(q).all() or np.any(np.diff(q, axis=-1) < 0):
                raise ValueError(
                    (study, h, model, "invalid quantiles on the matched evaluation set")
                )
            error = q[:, 6] - y
            pr = prob_stats(q, y)
            for group, idx in subsets.items():
                site = j[idx]
                d = np.bincount(site, weights=y[idx])
                active = d > 0
                ncrps = 100 * np.mean(
                    np.bincount(site, weights=pr["crps"][idx])[active] / d[active]
                )
                signed = 100 * error[idx] / scale_site[idx]
                tails = np.quantile(signed, [0.05, 0.5, 0.95])
                rows.append(
                    dict(
                        lead=h,
                        model=model,
                        group=group,
                        dates=len(np.unique(days[idx])),
                        min_hours=np.min(lead_hours[idx]),
                        max_hours=np.max(lead_hours[idx]),
                        **measures(error[idx], y[idx], site),
                        crps=pr["crps"][idx].mean(),
                        site_ncrps=ncrps,
                        coverage50=100 * pr["coverage50"][idx].mean(),
                        coverage80=100 * pr["coverage80"][idx].mean(),
                        coverage90=100 * pr["coverage90"][idx].mean(),
                        width80_kwh=pr["width80"][idx].mean(),
                        below80=100 * pr["below80"][idx].mean(),
                        above80=100 * pr["above80"][idx].mean(),
                        over_pct=100 * np.mean(error[idx] > 0),
                        signed_p05_pct=tails[0],
                        signed_p50_pct=tails[1],
                        signed_p95_pct=tails[2],
                    )
                )
            b = {
                metric: per_block(v[s])
                for metric, v in [
                    ("site_nmae", abs(error)),
                    ("site_ncrps", pr["crps"]),
                    ("coverage80", pr["coverage80"]),
                ]
            }
            store[(model, h)] = b
            n = per_block(np.ones(int(s.sum()))).sum(axis=0)
            bias = np.bincount(j[s], weights=error[s], minlength=ns)
            width = np.bincount(j[s], weights=pr["width80"][s], minlength=ns)
            over = np.bincount(j[s], weights=error[s] > 0, minlength=ns)
            for site in np.flatnonzero(denom > 0):
                per_site.append(
                    dict(
                        lead=h,
                        model=model,
                        site=roster.site.iloc[site],
                        trust=roster.organisation_name.iloc[site],
                        readings=n[site],
                        site_nmae=100 * b["site_nmae"][:, site].sum() / denom[site],
                        site_ncrps=100 * b["site_ncrps"][:, site].sum() / denom[site],
                        coverage80=100 * b["coverage80"][:, site].sum() / n[site],
                        site_bias=100 * bias[site] / denom[site],
                        width80_kwh=width[site] / n[site],
                        over_pct=100 * over[site] / n[site],
                    )
                )
        print(study, h, "scored", flush=True)
    paired = []
    slot_n = per_block(np.ones(int(s.sum())))
    for (m, h), scores in store.items():
        references = [(m, 1), ("chronos2_load", h)]
        if m in {"lgb_q_weather", "lgb_q_mobility"}:
            references.append(("lgb_q_calendar", h))
        if m == "lgb_q_calendar":
            references.extend([("lgb_q_load", h), ("t0gamma_load", h), ("chronos2_calendar", h)])
        for ref in dict.fromkeys(references):
            if (m, h) == ref:
                continue
            for metric, num in scores.items():
                diff = num - store[ref][metric]
                if metric == "coverage80":
                    boots = 100 * (counts @ diff).sum(1) / (counts @ slot_n).sum(1)
                    point = 100 * diff.sum() / slot_n.sum()
                else:
                    observed = bootstrap_y[complete_draws][:, active_sites]
                    ratios = (counts[complete_draws] @ diff[:, active_sites]) / observed
                    boots = 100 * ratios.mean(axis=1)
                    point = 100 * np.mean(diff.sum(0)[active_sites] / denom[active_sites])
                lo, hi = np.quantile(boots, [0.025, 0.975])
                paired.append(
                    dict(
                        lead=h,
                        model=m,
                        reference_lead=ref[1],
                        reference_model=ref[0],
                        metric=metric,
                        change_pp=point,
                        lo=lo,
                        hi=hi,
                        blocks=nb,
                        bootstrap_draws=len(boots),
                        dates=f.day[s].nunique(),
                    )
                )
    dest = out / "horizons"
    for name, data in [
        ("site_scores", rows),
        ("site_paired", paired),
        ("per_site", per_site),
        ("site_support", support),
    ]:
        pd.DataFrame(data).to_csv(dest / (name + ".csv"), index=False)


if __name__ == "__main__":
    for study in sys.argv[1:] or DATES:
        run(study)
