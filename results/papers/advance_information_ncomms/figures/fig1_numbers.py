"""Numbers of Figure 1 for the Results text: writes figures/fig1_numbers.json (v2 panel only).

Every number is defined next to its value in the JSON ("definition" fields) and uses the
definitions of ``_fig1`` (two pre-test years, 1 June 2023 to 31 May 2025, for every descriptive
statistic of panels b to d; local wall-clock time). Intervals are percentile bootstraps over
sites (10,000 resamples, seeded); sites are the unit of every comparison. A second confirmation
of the panel-d association: the same rank correlation in each pre-test year separately, and the
year-to-year rank stability of both quantities.

No site code, name, trust or postcode is written: the ledger's per-site entries are reduced to
counts.
"""

import json

import _fig1 as F
import _paper as P
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

RNG = np.random.default_rng(20261213)
BOOT = 10_000
YEARS = {
    "year 1": ("2023-06-01", "2024-05-31"),
    "year 2": ("2024-06-01", "2025-05-31"),
}


def r1(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 1)


def r3(v):
    return round(float(v), 3)


def summary(values):
    v = np.asarray(values, float)
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return {
        "n": len(v),
        "median": r1(q50),
        "p25": r1(q25),
        "p75": r1(q75),
        "min": r1(v.min()),
        "max": r1(v.max()),
    }


def boot_median_diff(a, b):
    """Median of a minus median of b, with a percentile bootstrap 95% interval (sites)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = RNG.integers(0, len(a), (BOOT, len(a)))
    ib = RNG.integers(0, len(b), (BOOT, len(b)))
    diff = np.median(a[ia], axis=1) - np.median(b[ib], axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"estimate": r1(np.median(a) - np.median(b)), "ci95": [r1(lo), r1(hi)]}


def boot_spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = RNG.integers(0, len(x), (BOOT, len(x)))
    rhos = np.array([spearmanr(x[i], y[i]).statistic for i in idx])
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    rho = spearmanr(x, y)
    return {
        "rho": r3(rho.statistic),
        "ci95": [r3(lo), r3(hi)],
        "p": float(f"{rho.pvalue:.3g}"),
        "n": len(x),
    }


def coverage(kwh, days):
    share = 100.0 * np.isfinite(kwh).mean(axis=1)  # date x site
    spans = {
        "before training (7 Dec 2022 to 31 May 2023)": (P.RECORD[0], "2023-05-31"),
        "pre-test years": P.PRETEST,
        "training": P.TRAIN,
        "validation": P.VALIDATION,
        "test": P.TEST,
        "2024 visit window": P.VISIT_2024,
        "whole record": P.RECORD,
    }
    out = {}
    for name, (lo, hi) in spans.items():
        m = days.date.between(lo, hi).to_numpy()
        part = share[m]
        out[name] = {
            "days": int(m.sum()),
            "mean_share_pct": r1(part.mean()),
            "site_days_complete_pct": r1(100 * (part == 100).mean()),
            "site_days_empty_pct": r1(100 * (part == 0).mean()),
        }
    first = np.array([days.date.iloc[np.flatnonzero(share[:, k] > 0)[0]] for k in range(77)])
    spring = days[days.clock_change & days.date.dt.month.eq(3)]
    return {
        "definition": "share of each site-day's 48 local half-hours with an original reading "
        "(present at every member meter, not estimated, interpolated, zero or screened out)",
        "by_period": out,
        "sites_reporting_on_first_day": int((first == days.date.iloc[0]).sum()),
        "last_first_reading_date": str(pd.Timestamp(first.max()).date()),
        "spring_clock_change_days_mean_share_pct": {
            str(d.date()): r1(share[i].mean())
            for i, d in zip(spring.index, spring.date, strict=True)
        },
    }


def sizes(sites):
    per_class = {}
    for use in P.USE_CLASS_ORDER:
        part = sites[sites.use.eq(use)]
        per_class[use] = {"n_chp": int(part.chp.sum()), **summary(part.mean_kw)}
    kw = sites.mean_kw
    return {
        "definition": "mean grid import over the pre-test years in kW (2 x mean kWh per "
        "half-hour over the half-hours with an original reading)",
        "all_sites": {**summary(kw), "max_over_min": r1(kw.max() / kw.min())},
        "sum_of_site_means_mw": round(float(kw.sum()) / 1000, 2),
        "by_use_class": per_class,
        "acute_minus_other_median_kw": boot_median_diff(
            kw[sites.acute], kw[~sites.acute.astype(bool)]
        ),
        "n_chp": int(sites.chp.sum()),
    }


def profiles(kwh, days, sites):
    rel = F.relative_profiles(kwh, days)
    times = pd.date_range("00:00", periods=P.SLOTS, freq="30min").strftime("%H:%M")
    out = {}
    for group in P.GROUP_ORDER:
        member = sites.group.eq(group).to_numpy()
        g = {"n_sites": int(member.sum())}
        for kind in P.DAY_KINDS:
            p = rel[kind][:, member]
            median_curve = np.median(p, axis=1)  # across sites
            k = int(np.argmax(median_curve))
            g[kind] = {
                "daytime_08_18_pct": summary(p[F.DAYTIME].mean(axis=0)),
                "night_00_05_pct": summary(p[F.NIGHT].mean(axis=0)),
                "median_curve_peak_pct": r1(median_curve[k]),
                "median_curve_peak_slot_start": times[k],
                "median_curve_min_pct": r1(median_curve.min()),
            }
        day_wd = rel["weekday"][F.DAYTIME].mean(axis=0)[member]
        for kind in ("Saturday", "Sunday", "bank holiday"):
            day_k = rel[kind][F.DAYTIME].mean(axis=0)[member]
            g[f"{kind} daytime reduction vs weekday (pct)"] = summary(100 * (1 - day_k / day_wd))
        out[group] = g
    counts, fewest = F.day_counts(kwh, days)
    return {
        "definition": "mean import per local half-hour over the pre-test days of a kind, % of "
        "the site's weekday mean (mean of its weekday profile); summaries are over sites; "
        "daytime 08:00-18:00, night 00:00-05:00; clock-change days left out",
        "days_per_kind": counts,
        "fewest_days_with_a_reading_in_any_slot_at_any_site": fewest,
        "clock_change_days_left_out": int((days.pretest & days.clock_change).sum()),
        "groups": out,
    }


def rhythm_numbers(kwh, days, sites):
    r = F.rhythm(kwh, days, sites).join(sites[["use", "group", "chp", "acute", "inpatient"]])
    acute = r.acute.astype(bool)
    inpatient = r.inpatient.astype(bool)
    out = {
        "definition": {
            "weekend_reduction_pct": "100 x (1 - weekend / weekday mean import over "
            "08:00-18:00); weekend pools Saturdays and Sundays; weekdays exclude bank holidays",
            "night_floor_pct": "weekday mean import over 00:00-05:00, % of the weekday mean",
        }
    }
    for col in ("weekend_reduction_pct", "night_floor_pct"):
        col_out = {
            "all": summary(r[col]),
            "inpatient": summary(r.loc[inpatient, col]),
            "non-inpatient": summary(r.loc[~inpatient, col]),
            "inpatient_minus_noninpatient_median": boot_median_diff(
                r.loc[inpatient, col], r.loc[~inpatient, col]
            ),
            "mann_whitney_p_inpatient_vs_noninpatient": float(
                f"{mannwhitneyu(r.loc[inpatient, col], r.loc[~inpatient, col]).pvalue:.3g}"
            ),
            "by_use_class": {u: summary(r.loc[r.use.eq(u), col]) for u in P.USE_CLASS_ORDER},
            "recorded_null_acute_vs_other": {
                "note": "the first split of panels c and d; it does not separate the sites",
                "acute": summary(r.loc[acute, col]),
                "other sites": summary(r.loc[~acute, col]),
                "acute_minus_other_median": boot_median_diff(r.loc[acute, col], r.loc[~acute, col]),
                "mann_whitney_p_acute_vs_other": float(
                    f"{mannwhitneyu(r.loc[acute, col], r.loc[~acute, col]).pvalue:.3g}"
                ),
            },
        }
        out[col] = col_out
    out["spearman_night_floor_vs_weekend_reduction"] = {
        "all sites": boot_spearman(r.night_floor_pct, r.weekend_reduction_pct),
        "without on-site CHP": boot_spearman(
            r.night_floor_pct[~r.chp], r.weekend_reduction_pct[~r.chp]
        ),
        "inpatient": boot_spearman(
            r.night_floor_pct[inpatient], r.weekend_reduction_pct[inpatient]
        ),
        "non-inpatient": boot_spearman(
            r.night_floor_pct[~inpatient], r.weekend_reduction_pct[~inpatient]
        ),
        "acute (recorded with the null split)": boot_spearman(
            r.night_floor_pct[acute], r.weekend_reduction_pct[acute]
        ),
        "other sites (recorded with the null split)": boot_spearman(
            r.night_floor_pct[~acute], r.weekend_reduction_pct[~acute]
        ),
    }
    by_year = {}
    for name, (lo, hi) in YEARS.items():
        by_year[name] = F.rhythm(kwh, days, sites, period=days.date.between(lo, hi))
    a, b = by_year["year 1"], by_year["year 2"]
    out["second_confirmation_by_pretest_year"] = {
        "years": YEARS,
        "spearman_within_year": {
            name: boot_spearman(v.night_floor_pct, v.weekend_reduction_pct)
            for name, v in by_year.items()
        },
        "year_to_year_spearman_weekend_reduction": r3(
            spearmanr(a.weekend_reduction_pct, b.weekend_reduction_pct).statistic
        ),
        "year_to_year_spearman_night_floor": r3(
            spearmanr(a.night_floor_pct, b.night_floor_pct).statistic
        ),
        "weekend_reduction_year1_vs_year2": {
            "definition": "Spearman rank correlation over sites between the weekend daytime "
            "reduction computed on pre-test year 1 and on pre-test year 2 alone",
            **boot_spearman(a.weekend_reduction_pct, b.weekend_reduction_pct),
        },
        "night_floor_year1_vs_year2": boot_spearman(a.night_floor_pct, b.night_floor_pct),
    }
    outlier = r.night_floor_pct.idxmax()
    out["largest_night_floor_site"] = {
        "use": r.loc[outlier, "use"],
        "chp": bool(r.loc[outlier, "chp"]),
        "night_floor_pct": r1(r.loc[outlier, "night_floor_pct"]),
        "weekend_reduction_pct": r1(r.loc[outlier, "weekend_reduction_pct"]),
    }
    out["sites_with_night_floor_over_100_pct"] = int((r.night_floor_pct > 100).sum())
    return out


def main():
    kwh, days, sites = F.load()
    ledger = P.v2_ledger()
    numbers = {
        "source": "results/experiments/hospital_forecast_v2 (panel.npz, roster.csv, ledger.json)",
        "pretest_years": P.PRETEST,
        "record": P.RECORD,
        "splits": P.SPLITS,
        "visit_2024_window": P.VISIT_2024,
        "panel": {
            "sites": int(ledger["roster_sites"]),
            "member_meters": int(ledger["member_meters"]),
            "duplicate_meters_dropped": len(ledger["duplicate_meters_dropped"]),
            "outlier_readings_screened_pretest_thresholds": ledger[
                "outlier_readings_pretest_thresholds"
            ],
            "outlier_readings_in_test": ledger["outlier_readings_in_test"],
            "zero_readings_treated_as_missing": ledger["zero_readings_reinstated"],
            "sites_by_use_class": sites.use.value_counts().reindex(P.USE_CLASS_ORDER).to_dict(),
            "acute": int(sites.acute.sum()),
            "inpatient": int(sites.inpatient.sum()),
            "on_site_chp": int(sites.chp.sum()),
            "on_site_chp_acute": int((sites.chp & sites.acute).sum()),
            "on_site_chp_inpatient": int((sites.chp & sites.inpatient).sum()),
            "sites_with_several_meters": int(sites.meters.gt(1).sum()),
        },
        "a_coverage": coverage(kwh, days),
        "b_size": sizes(sites),
        "c_profiles": profiles(kwh, days, sites),
        "d_rhythm": rhythm_numbers(kwh, days, sites),
    }
    path = P.FIG / "fig1_numbers.json"
    path.write_text(json.dumps(numbers, indent=1, default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
