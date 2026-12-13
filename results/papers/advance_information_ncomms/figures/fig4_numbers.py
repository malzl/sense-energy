"""Numbers of Figure 4 for the Results text: writes figures/fig4_numbers.json.

Everything is read from frozen result files (definitions in ``_fig4``); no forecast is made or
scored. Units: site-scaled WIS in % of the site's mean import over the training period (panel a:
1 June 2023 to 30 March 2025; panel b: the 2024 cohort's training months, 1 April to
29 September 2024); changes in percentage points ("points"); warning shares in % of site-days or
of events.

Sign conventions: panel a, change = calendar minus history only (B - A; negative = the calendar
helps), as in Figure 3 (the H4 source uses gain = A - B; both are given); panel b, arm with visits
minus baseline (positive = worse with visits); panel d, Chronos-3 Large with calendar minus the
other model (negative = Chronos-3 Large with calendar misses fewer events; warning.py stores the
opposite sign, also given).

Intervals: panel a, (i) bootstrap over the 18 held-out trusts of the per-trust difference in mean
squared error, (ii) bootstrap over holiday periods (Christmas to New Year, Easter, each single
holiday) with the 18 leave-one-trust-out fits repeated in every draw, and the range of
leave-one-period-out estimates; panel b, bootstrap over the 15 held-out trusts, plus the audit's
moving-block bootstrap over dates (visits arm only); panel d, warning.py's 14-day block bootstrap
of target days. All 3,999 draws, 95% percentile intervals, seed 413.

No site code, name, trust or postcode is written; trusts carry the anonymous index of ``_fig4``.
"""

import json

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def r2(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 2)


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def loto_difference(gain, contrast, trust) -> float:
    """Mean over held-out trusts of MSE(modifier) - MSE(constant), as in advance.py."""
    diffs = []
    for t in np.unique(trust):
        tr, te = trust != t, trust == t
        x, y = contrast[tr], gain[tr]
        xm, ym = x.mean(), y.mean()
        slope = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
        pred = ym + slope * (contrast[te] - xm)
        diffs.append(((gain[te] - pred) ** 2).mean() - ((gain[te] - ym) ** 2).mean())
    return float(np.mean(diffs))


def panel_a() -> dict:
    cases = F.modifier_cases()
    table = F.loto(cases)
    check = F.check_loto(table)
    diff = table.mse_modifier - table.mse_constant
    g, c, t = cases.gain.to_numpy(), cases.contrast.to_numpy(), cases.trust.to_numpy()
    point = loto_difference(g, c, t)
    assert np.isclose(point, diff.mean())

    periods = cases.period.to_numpy()
    groups = {p: np.flatnonzero(periods == p) for p in pd.unique(periods)}
    keys = list(groups)
    rng = np.random.default_rng(F.SEED)
    boots = []
    for _ in range(F.DRAWS):
        idx = np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        boots.append(loto_difference(g[idx], c[idx], t[idx]))
    lopo = [loto_difference(g[periods != p], c[periods != p], t[periods != p]) for p in keys]
    trust_lo, trust_hi = F.trust_bootstrap(diff)
    err_mod = (table.observed - table.predicted_modifier).abs()
    err_const = (table.observed - table.predicted_constant).abs()
    better = int(table.modifier_better.sum())
    return {
        "definition": (
            "Holiday cases of advance.py H4 (one site and weekday bank holiday, one-day lead, "
            "Chronos-3 Large with all history up to 32,768 half-hours). change = B - A (calendar "
            "minus history only, points); gain = A - B. For each trust, gain = b0 + b1 x contrast "
            "is fitted by least squares to the other 17 trusts' cases; constant = the other "
            "trusts' mean gain. mse = mean squared error over the held-out trust's cases "
            "(points^2), averaged over trusts with equal weight. Trust-mean values (panel a "
            "points): mean over the trust's cases of the observed change and of each prediction."
        ),
        "cases": len(cases),
        "sites": int(cases.j.nunique()),
        "trusts": int(cases.trust.nunique()),
        "holiday_dates": int(cases.day.nunique()),
        "holiday_periods": len(keys),
        "sites_per_trust_range": [int(table.sites.min()), int(table.sites.max())],
        "cases_per_trust_range": [int(table.cases.min()), int(table.cases.max())],
        "trusts_with_one_site": int(table.sites.eq(1).sum()),
        "loto_mse_modifier": r2(check["mse_modifier"]),
        "loto_mse_constant": r2(check["mse_constant"]),
        "reproduces_advance_py": True,
        "loto_mse_difference": r2(point),
        "loto_mse_relative_change_pct": round(100.0 * point / check["mse_constant"], 1),
        "loto_mse_difference_ci95_trust_bootstrap": [r2(trust_lo), r2(trust_hi)],
        "loto_mse_difference_ci95_period_bootstrap": [
            r2(np.quantile(boots, 0.025)),
            r2(np.quantile(boots, 0.975)),
        ],
        "loto_mse_difference_leave_one_period_out": [r2(min(lopo)), r2(max(lopo))],
        "trusts_better": better,
        "sign_test_p_one_sided": r3(binomtest(better, len(table), 0.5, "greater").pvalue),
        "sign_test_p_two_sided": r3(binomtest(better, len(table), 0.5).pvalue),
        "trusts_worse": [
            {"trust": int(r.trust), "sites": int(r.sites), "cases": int(r.cases)}
            for r in table[~table.modifier_better].itertuples()
        ],
        "trust_mean_abs_error_modifier": r2(err_mod.mean()),
        "trust_mean_abs_error_constant": r2(err_const.mean()),
        "trusts_mean_closer_with_modifier": int((err_mod < err_const).sum()),
        "observed_trust_mean_change_range": [r2(table.observed.min()), r2(table.observed.max())],
        "predicted_modifier_range": [
            r2(table.predicted_modifier.min()),
            r2(table.predicted_modifier.max()),
        ],
        "predicted_constant_range": [
            r2(table.predicted_constant.min()),
            r2(table.predicted_constant.max()),
        ],
        "loto_slope_gain_range": [r2(table.slope_gain.min()), r2(table.slope_gain.max())],
        "loto_change_per_10_points_contrast_range": [
            r2(-table.slope_gain.max() / 10.0),
            r2(-table.slope_gain.min() / 10.0),
        ],
        "trust_mean_contrast_pct_range": [
            r2(table.contrast_pct.min()),
            r2(table.contrast_pct.max()),
        ],
    }


def panel_b() -> dict:
    path = F.VISITS / "by_trust.csv"
    if not path.exists():
        return {"status": "visits/by_trust.csv not written yet"}
    data = pd.read_csv(P.FIG / "fig4b_visit_transfer_data.csv")
    means = data[data.kind.eq("mean over trusts")].set_index("arm")
    trusts = data[data.kind.eq("trust")]
    ref = F.visit_aggregates()
    blocks = F.visit_blocks()
    t = F.visits_by_trust("wis")
    out = {
        "definition": (
            "2024 visit cohort, 31 sites, 15 trusts, 1 Nov to 31 Dec 2024 (61 dates, 87,204 "
            "original half-hours), one-day lead. For each trust a pooled LightGBM quantile model is "
            "fitted on the other 14 trusts and scored at the held-out trust. change = arm minus "
            "baseline (meter + calendar + issued temperature) in WIS (% of the site's mean import "
            "over 1 Apr to 29 Sep 2024), site means averaged within trust, trusts weighted "
            "equally; positive = worse with visits. Arms: visits = log visits at D-2 and D-7; "
            "visits one week older = D-9 and D-14; visit deviations = each lag minus the median of "
            "its four preceding same weekdays."
        ),
        "trusts": int(t.trust.nunique()),
        "sites": int(t[t.arm.eq("base")].sites.sum()),
        "sites_per_trust_range": [
            int(t[t.arm.eq("base")].sites.min()),
            int(t[t.arm.eq("base")].sites.max()),
        ],
        "baseline_wis_equal_trust": r3(t[t.arm.eq("base")].loss.mean()),
        "baseline_wis_trust_range": [
            r2(t[t.arm.eq("base")].loss.min()),
            r2(t[t.arm.eq("base")].loss.max()),
        ],
    }
    for arm, label in F.VISIT_ARMS.items():
        m = means.loc[arm]
        part = trusts[trusts.arm.eq(arm)]
        out[label.replace("\n", " ")] = {
            "change": r3(m.change),
            "ci95_trust_bootstrap": [r3(m.lo), r3(m.hi)],
            "relative_change_pct": round(100.0 * m.change / ref.loc["base", "equal_trust"], 2),
            "trusts_worse": int(m.trusts_worse),
            "trusts": int(m.trusts),
            "median_trust_change": r3(m["median"]),
            "trust_change_range": [r3(part.change.min()), r3(part.change.max())],
            "equal_site_change_audit": r3(ref.loc[arm, "delta_site"]),
            "omit_one_trust_range_audit": [
                r3(ref.loc[arm, "omit_trust_min"]),
                r3(ref.loc[arm, "omit_trust_max"]),
            ],
        }
    out["visits"]["block_bootstrap_audit"] = {
        f"{int(b)}-day blocks": [r3(r.lo), r3(r.hi)] for b, r in blocks.iterrows()
    }
    out["visits"]["delete_one_block_range_audit_14_day"] = [
        r3(blocks.loc[14, "delete_min"]),
        r3(blocks.loc[14, "delete_max"]),
    ]
    out["note"] = (
        "Block intervals (audit visit_uncertainty.py: circular moving blocks of dates, jointly "
        "over trusts and both arms) exist for the visits arm only."
    )
    return out


def panel_cd() -> dict:
    s = F.warning_summary()
    present = F.warning_models_present()
    curves = F.warning_curves()
    out = {
        "definition": (
            "Event: a site's largest half-hour import on the target day exceeds the 90th "
            "percentile of its daily maxima over complete training days. Test year, one-day lead, "
            "target days with all 48 half-hours original. Warning when the forecast probability "
            "of the event (identical-rank daily maximum of the 13 quantiles) reaches a threshold "
            "(0.05 to 0.95 by 0.01; probabilities are confined to [0.05, 0.95]). Matched rate: "
            "each model warns on its top k = round(event rate x site-days) site-days (ties broken "
            "by the forecast median of the daily maximum / threshold), so missed share = false "
            "share. Differences: 14-day block bootstrap of target days, 3,999 draws."
        ),
        "site_days": s["site_days"],
        "events": s["events"],
        "event_rate_pct": r2(100.0 * s["event_rate"]),
        "sites": s["sites"],
        "warnings_at_matched_rate": int(round(s["event_rate"] * s["site_days"])),
        "models_missing": [F.wname(k) for k in F.WARNING_ORDER if k not in present],
        "models": {},
    }
    for key in present:
        m = s["models"][key]
        row = {
            "missed_at_matched_rate_pct": round(100.0 * m["missed_at_matched_rate"], 1),
            "false_warnings_at_matched_rate_pct": round(100.0 * m["false_at_matched_rate"], 1),
            "brier": round(m["brier"], 4),
            "largest_warning_rate_below_all_days_pct": r2(
                100.0 * curves[curves.model.eq(key) & ~curves.all_days].warning_rate.max()
            ),
        }
        if "missed_minus_flag" in m:
            row["reference_minus_model_pts"] = round(-100.0 * m["missed_minus_flag"], 1)
            row["reference_minus_model_ci95"] = [
                round(-100.0 * m["missed_minus_flag_hi"], 1),
                round(-100.0 * m["missed_minus_flag_lo"], 1),
            ]
            row["model_minus_reference_pts"] = round(100.0 * m["missed_minus_flag"], 1)
            row["model_minus_reference_ci95"] = [
                round(100.0 * m["missed_minus_flag_lo"], 1),
                round(100.0 * m["missed_minus_flag_hi"], 1),
            ]
            row["events_missed_difference"] = int(round(m["missed_minus_flag"] * s["events"]))
        out["models"][F.wname(key)] = row
    return out


def main():
    numbers = {
        "about": (
            "Figure 4 numbers (does advance information travel, and does it change a decision?). "
            "Units: WIS in % of the site's training-period mean import; changes in percentage "
            "points. Signs: panel a calendar minus history only; panel b with visits minus "
            "without; panel d Chronos-3 Large with calendar minus model (negative favours "
            "the reference). Sources: results/experiments/hospital_forecast_v2/{advance, visits, "
            "warning} and results/papers/hospital_forecasting_audit/visit_*.csv."
        ),
        "panel_a_holiday_transfer": panel_a(),
        "panel_b_visit_transfer": panel_b(),
        "panels_c_d_warning": panel_cd(),
    }
    path = P.FIG / "fig4_numbers.json"
    path.write_text(json.dumps(numbers, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
