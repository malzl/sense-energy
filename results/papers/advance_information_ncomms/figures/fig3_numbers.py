"""Numbers of Figure 3 for the Results text: writes figures/fig3_numbers.json.

Everything is read from the frozen outputs of the advance-information tests (``P.ADVANCE``); no
forecast is made or scored. Definitions are in ``_fig3`` and repeated next to each block. Units:
site-scaled WIS in % of the site's mean import over the training period (1 June 2023 to
30 March 2025); changes in percentage points ("points").
Sign convention of Figure 3: change = arm B (with holiday calendar) minus arm A (history only);
negative = the calendar helps. The H4 source and its slope use the gain A - B (positive = helps);
both signs are given.

Intervals: event contrasts (H1, H3, labelled examples, H4 slope) resample holiday periods
(Christmas to New Year, Easter, each single holiday) with replacement, 3,999 draws, 95%
percentile interval, plus the range of leave-one-period-out estimates; ordinary-day contrasts
(H2) resample 14-day calendar blocks jointly over sites, 3,999 draws.

No site code, name, trust or postcode is written; sites carry the anonymous index only.
"""

import json

import _fig3 as F
import _paper as P
import numpy as np
import pandas as pd


def r2(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 2)


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def event_row(r) -> dict:
    out = {
        "change": r2(r.estimate),
        "ci95": [r2(r.lo), r2(r.hi)],
        "leave_one_period_out": [r2(r.lopo_min), r2(r.lopo_max)],
        "dates": int(r.dates),
        "periods": int(r.periods),
        "dates_better": int(r.dates_better),
        "cases": int(r.cases),
    }
    if pd.notna(getattr(r, "level_with", np.nan)):
        out.update(
            wis_with=r2(r.level_with),
            wis_without=r2(r.level_without),
            bias_with=r2(r.bias_with),
            bias_without=r2(r.bias_without),
        )
    return out


def h1_block(c):
    h1 = c[c.test.eq("H1")]
    out = {
        "definition": (
            "Chronos-3 Large, all available history up to 32,768 half-hours, one-day lead: arm B "
            "(bank-holiday indicator as past and future input) minus arm A (meter history only). "
            "change = mean over dates of the equal-site mean of B - A in site-scaled WIS (points); "
            "wis_with / wis_without = mean site-scaled WIS of B / A (%); bias = mean of median "
            "minus outcome (% of training-period mean import, positive = forecast too high). "
            "Groups: holiday = weekday bank holiday; after = first weekday after a holiday that is "
            "not itself a holiday; placebo = same weekday one week before (skipped if a holiday). "
            "Splits: confirm = holidays 2 Jan 2023 to 26 May 2025 (22); dev = the 7 test-year "
            "holidays; all = both (29); after/placebo take the split of their holiday."
        )
    }
    for group in ["holiday", "after", "placebo"]:
        for split in ["confirm", "dev", "all"]:
            r = h1[h1.group.eq(group) & h1.split.eq(split)].iloc[0]
            row = event_row(r)
            if group == "holiday":
                row["relative_change_pct"] = r1pct(r.level_with, r.level_without)
            out[f"{group}_{split}"] = row
    return out


def r1pct(with_, without):
    return round(100.0 * (with_ - without) / without, 1)


def dates_block():
    d = F.holiday_dates()
    out = {
        "definition": (
            "Per weekday bank holiday: equal-site mean site-scaled WIS of arm A (history only) and "
            "arm B (with holiday calendar); change = B - A (points)."
        ),
        "n_dates": len(d),
    }
    for split, part in [
        ("confirm", d[d.split.eq("confirm")]),
        ("dev", d[d.split.eq("dev")]),
        ("all", d),
    ]:
        out[split] = {
            "dates": len(part),
            "dates_better": int((part.change < 0).sum()),
            "wis_without_range": [r2(part.wis_a.min()), r2(part.wis_a.max())],
            "wis_with_range": [r2(part.wis_b.min()), r2(part.wis_b.max())],
            "change_range": [r2(part.change.min()), r2(part.change.max())],
            "change_median": r2(part.change.median()),
        }
    ev = pd.read_parquet(P.V2 / "inputs/events.parquet", columns=["day", "group", "j"])
    per_date = ev[ev.group.eq("holiday")].groupby("day").j.nunique()
    out["eligible_sites_per_date"] = {
        "min": int(per_date.min()),
        "median": float(per_date.median()),
        "max": int(per_date.max()),
        "note": "eligible holiday cases before scoring; 3 cases hold no scored half-hour",
    }
    worse = d[d.change > 0]
    out["dates_where_calendar_worse"] = [
        {
            "day": r.day.strftime("%Y-%m-%d"),
            "wis_without": r2(r.wis_a),
            "wis_with": r2(r.wis_b),
            "change": r2(r.change),
        }
        for r in worse.itertuples()
    ]
    return out


def h2_block():
    h2 = F.h2()
    if h2 is None:
        return {"status": "not yet written to summary.json when this file was made"}
    out = {
        "definition": (
            "Dense test year (1 June 2025 to 8 May 2026), one-day lead, every eligible site-day. "
            "Subsets: ordinary = non-holiday test days; holiday = the 7 test-year weekday bank "
            "holidays; all = every test day. flag_minus_history = B - A; switch = B on bank "
            "holidays and A otherwise; change = equal-site mean of site mean (difference / "
            "training-period mean import), points; interval: 14-day block bootstrap, 3,999 draws; "
            "sites_better = sites whose mean difference is negative. history / flag / switch = "
            "site-scaled WIS (%) of A, B and the switch."
        )
    }
    out["scored_cases"] = h2_counts()
    for subset, v in h2.items():
        block = {}
        for key, val in v.items():
            if isinstance(val, dict):
                block[key] = {
                    "change": r3(val["change"]),
                    "ci95": [r3(val["lo"]), r3(val["hi"])],
                    "blocks": val["blocks"],
                    "draws": val["draws"],
                    "sites_better": val["sites_better"],
                    "sites": val["sites"],
                }
            else:
                block[f"wis_{key}"] = r2(val)
        out[subset] = block
    return out


def h2_counts() -> dict:
    """Scored test-year site-days and dates of the H2 subsets (clock-change days are not scored)."""
    import sys

    path = str(P.ROOT / "code/scripts/hospital_forecast_v2")
    if path not in sys.path:
        sys.path.insert(0, path)
    from score import test_cases

    tc = test_cases(1)
    tc = tc[~tc.clock_change.astype(bool)]
    hol = tc.holiday.astype(bool)
    return {
        name: {
            "site_days": int(sel.sum()),
            "dates": int(tc.day[sel].nunique()),
            "sites": int(tc.j[sel].nunique()),
        }
        for name, sel in [("ordinary", ~hol), ("holiday", hol), ("all", hol | ~hol)]
    }


def h3_block(c):
    h3 = c[c.test.eq("H3")]
    out = {
        "definition": (
            "History tests on weekday bank holidays. 'flag at N' = B - A of Chronos-3 Large with "
            "N half-hours of history, on holiday cases with at least 32,768 half-hours of history "
            "(14 dates); 'interaction' = (B - A at 32,768) minus (B - A at N) on the same cases; "
            "'older labels removed' = B with the indicator kept only for holidays inside the last "
            "672 half-hours minus B (full history), on the full-history cases and on all 29 "
            "holidays; Chronos-2 and Chronos-3 Base: B - A on all 29 holidays."
        )
    }
    for r in h3.itertuples():
        key = r.label
        if r.label == "older labels removed":
            key += " (full-history cases)" if r.dates < 29 else " (all holidays)"
        out[key] = event_row(r)
    return out


def dose_block():
    pooled = F.labelled_dose(pooled_only=True)
    counts = F.labelled_dose(pooled_only=False)
    out = {
        "definition": (
            "Calendar gain B - A of the same model and history (points) on weekday bank holidays, "
            "by the number of earlier weekday bank holidays wholly inside the arm's history window "
            "at the issue (window = later of the context limit and the site's first original "
            "reading; for 'older labels removed' only the last 672 half-hours count). "
            f"Cells with fewer than {F.MIN_DATES} dates are not drawn in panel c."
        ),
        "pooled": {},
        "by_count": {},
    }
    for r in pooled.itertuples():
        row = event_row(r)
        row["drawn_in_panel_c"] = bool(r.dates >= F.MIN_DATES)
        out["pooled"].setdefault(P.arm_name(r.arm), {})[P.VIEW_NAMES[r.seen]] = row
    for arm, part in counts.groupby("arm", sort=False):
        out["by_count"][P.arm_name(arm)] = {
            str(r.seen) + (" or more" if r.seen == "12" else ""): {
                "change": r2(r.estimate),
                "ci95": [r2(r.lo), r2(r.hi)],
                "dates": int(r.dates),
                "cases": int(r.cases),
            }
            for r in part.itertuples()
        }
    drawn = pooled[pooled.dates >= F.MIN_DATES]
    for seen in ("0", ">=1"):
        part = drawn[drawn.seen.eq(seen)]
        out[f"drawn_range_{seen}"] = {
            "all_drawn_arms": [r2(part.estimate.min()), r2(part.estimate.max())],
            "chronos3_large_only": [
                r2(part[part.arm.str.startswith("large")].estimate.min()),
                r2(part[part.arm.str.startswith("large")].estimate.max()),
            ],
        }
    out["dropped_cells"] = [
        {
            "arm": P.arm_name(r.arm),
            "cell": P.VIEW_NAMES[r.seen],
            "dates": int(r.dates),
            "cases": int(r.cases),
            "change": r2(r.estimate),
        }
        for r in pooled[pooled.dates < F.MIN_DATES].itertuples()
    ]
    return out


def h4_block():
    h4 = F.summary()["H4"]
    sites = pd.read_csv(P.FIG / "fig3d_working_week_data.csv")
    cases = pd.read_csv(P.ADVANCE / "modifier_cases.csv")
    out = {
        "definition": (
            "Per holiday case: gain = A - B (points) and contrast = 1 - weekend/weekday mean import "
            "over 08:00 to 18:00 in the 12 weeks before the issue, bank holidays excluded "
            "(fraction; x 100 = %). Least-squares line gain = intercept + slope x contrast over the "
            "cases; slope interval: holiday-period bootstrap of the case regression, 3,999 draws; "
            "leave-one-trust-out: fit without each trust, mean squared prediction error of the "
            "omitted trust's cases (points^2) against the constant gain of the other trusts."
        ),
        "slope_gain_per_unit_contrast": r3(h4["slope"]),
        "slope_ci95": [r3(h4["slope_lo"]), r3(h4["slope_hi"])],
        "gain_per_10_points_of_contrast": r2(h4["slope"] / 10.0),
        "gain_per_10_points_ci95": [r2(h4["slope_lo"] / 10.0), r2(h4["slope_hi"] / 10.0)],
        "intercept_gain": r3(h4["intercept"]),
        "figure_sign_line": "change (B - A) = -intercept - slope x contrast",
        "cases": h4["cases"],
        "sites": h4["sites"],
        "trusts": h4["trusts"],
        "loto_mse_modifier": r2(h4["lotO_mse_modifier"]),
        "loto_mse_constant": r2(h4["lotO_mse_constant"]),
        "loto_trusts_better": h4["trusts_better"],
        "site_spearman_gain_vs_contrast": r3(h4["site_spearman"]),
        "cases_per_site_range": [
            int(cases.groupby("j").size().min()),
            int(cases.groupby("j").size().max()),
        ],
        "site_contrast_pct": {
            "median": r2(sites.contrast_pct.median()),
            "range": [r2(sites.contrast_pct.min()), r2(sites.contrast_pct.max())],
        },
        "site_change": {
            "median": r2(sites.change.median()),
            "range": [r2(sites.change.min()), r2(sites.change.max())],
            "sites_negative": int((sites.change < 0).sum()),
        },
        "by_group_median": {
            g: {
                "sites": int(len(p)),
                "contrast_pct": r2(p.contrast_pct.median()),
                "change": r2(p.change.median()),
            }
            for g, p in sites.groupby("group")
        },
    }
    return out


def main():
    c = F.contrasts()
    numbers = {
        "about": (
            "Figure 3 numbers. Units: site-scaled WIS in % of the site's mean import over the training period; "
            "changes in percentage points. Sign: B - A (negative = holiday calendar helps) unless "
            "a key says gain (A - B). Sources: results/experiments/hospital_forecast_v2/advance."
        ),
        "H1_holiday_information": h1_block(c),
        "panel_a_dates": dates_block(),
        "H2_ordinary_days": h2_block(),
        "H3_history": h3_block(c),
        "panel_c_labelled_examples": dose_block(),
        "H4_working_week": h4_block(),
    }
    numbers["H1_holiday_information"]["sites_with_holiday_cases"] = int(F.modifier_sites().shape[0])
    if "dev_holidays_benchmark" in F.summary():
        numbers["test_year_holiday_wis_other_models"] = {
            "definition": "Site-scaled WIS (%) of every one-day forecast file on the 7 test-year "
            "holidays (keys are forecast file names, for lookup only).",
            **{k: r2(v) for k, v in F.summary()["dev_holidays_benchmark"].items()},
        }
    path = P.FIG / "fig3_numbers.json"
    path.write_text(json.dumps(numbers, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
