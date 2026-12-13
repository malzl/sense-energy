"""Numbers of Figure 2 and Table 1 for the Results text: writes figures/fig2_numbers.json.

Everything is read from the frozen score tables of ``fig2_scores.py`` (the v2 scorer's own
``Panel`` class) and the panel data files; no forecast is made or scored here. Units: site-scaled
WIS and CRPS in % of the site's training-period mean import (sites weighted equally); differences
in percentage points ("points"), a - b, negative = a better; coverage in % of scored half-hours.
Intervals: 95% percentile intervals from the scorer's paired 14-day block bootstrap (3,999 draws,
seed 413), conditional on the fitted models. Models that have no forecast file yet are listed
under ``missing``; their numbers are absent (never 0). No site code, name or trust is written.
"""

import json

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd


def r2(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 2)


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def pair(pairs, a, b, lead):
    p = pairs[pairs.lead.eq(lead) & pairs.a.eq(a) & pairs.b.eq(b)]
    if p.empty:
        return None
    p = p.iloc[0]
    return {
        "change": r3(p.change),
        "ci95": [r3(p.lo), r3(p.hi)],
        "sites_better": int(p.sites_better),
        "sites": int(p.sites),
        "blocks": int(p.blocks),
        "draws": int(p.draws),
    }


def sample_block(m):
    out = {
        "definition": (
            "Every eligible test case (site-day) from 1 June 2025 to 8 May 2026 at each lead "
            "(own-origin eligibility: at least 269 of the 336 half-hours before the issue and one "
            "of the last 48 original); scored half-hours = original readings, clock-change days "
            "masked. Blocks = 14-day calendar blocks of target days for the bootstrap."
        )
    }
    for lead, v in m["panels"].items():
        out[lead] = v
    return out


def ladder_block(s):
    wis = F.score_grid("wis")
    out = {
        "definition": (
            "Site-scaled WIS (%) of every model at each lead; skill_vs_weekly_persistence = 1 - "
            "WIS / WIS of weekly persistence at the same lead (identical cases), in %. "
            "Keys are display names (pretrained models with history in half-hours)."
        ),
        "wis": {},
        "skill_vs_weekly_persistence_pct": {},
        "change_lead1_to_lead14": {},
    }
    for key in F.MODEL_ORDER:
        label = F.name(key, history=True)
        row = {f"d{lead:02d}": r2(wis.loc[key, lead]) for lead in F.LEADS}
        if all(v is None for v in row.values()):
            continue
        out["wis"][label] = row
        out["skill_vs_weekly_persistence_pct"][label] = {
            f"d{lead:02d}": r2(100 * (1 - wis.loc[key, lead] / wis.loc["weekly_persistence", lead]))
            for lead in F.LEADS
        }
        out["change_lead1_to_lead14"][label] = r2(wis.loc[key, 14] - wis.loc[key, 1])
    lead1 = s[s.lead.eq(1)].set_index("model")
    out["lead1_secondary"] = {
        F.name(k, history=True): {
            "crps_pct": r2(r.crps),
            "mae_median_pct": r2(r.ae),
            "bias_median_pct": r2(r.bias),
            "cover80_pct": r2(r.cover80),
            "width80_kwh": r2(r.width80_kwh),
            "wis_kwh": r3(r.wis_kwh),
            "wis_trust_equal_pct": r2(r.wis_trust_equal),
        }
        for k, r in lead1.reindex([k for k in F.MODEL_ORDER if k in lead1.index]).iterrows()
    }
    return out


def contrasts_block(pairs):
    out = {
        "definition": (
            "Chronos-3 Large (32,768 half-hours, no covariates) minus each model, site-scaled WIS "
            "points, equal-site mean on identical half-hours; sites_better = sites whose own mean "
            "difference is negative."
        )
    }
    for key in F.MODEL_ORDER:
        if key == F.REFERENCE:
            continue
        row = {f"d{lead:02d}": pair(pairs, F.REFERENCE, key, lead) for lead in F.LEADS}
        if any(row.values()):
            out[F.name(key, history=True)] = row
    return out


def panel_a():
    d = pd.read_csv(P.FIG / "fig2a_fan_data.csv")
    s = F.sites()
    s = s[s.lead.eq(1) & s.model.eq(F.REFERENCE)].merge(
        F.site_index()[["site", "group"]], on="site"
    )
    inp = s[s.group.eq("inpatient")]
    site = int(d.site.iloc[0])
    y, lo, hi = d.observed_kwh, d.q10_kwh, d.q90_kwh
    return {
        "definition": (
            "Example fan: Chronos-3 Large, 32,768 half-hours, no covariates, lead 1. Site = the "
            "inpatient site whose test-year site-scaled WIS is closest to the median of the "
            "inpatient sites; week = first Monday-Sunday week from 1 October 2025 with no bank "
            "holiday or clock change and all 336 half-hours original at that site."
        ),
        "site_index": site,
        "inpatient_sites": int(len(inp)),
        "site_wis_pct": r2(s.set_index("site").wis[site]),
        "inpatient_median_wis_pct": r2(inp.wis.median()),
        "inpatient_wis_range_pct": [r2(inp.wis.min()), r2(inp.wis.max())],
        "week": [d.date.iloc[0], d.date.iloc[-1]],
        "half_hours": int(len(d)),
        "week_inside_80_pct": r2(100 * ((y >= lo) & (y <= hi)).mean()),
        "week_inside_50_pct": r2(100 * ((y >= d.q25_kwh) & (y <= d.q75_kwh)).mean()),
        "week_observed_kwh_range": [r2(y.min()), r2(y.max())],
    }


def panel_c(pairs):
    wis = F.score_grid("wis")[1]
    out = {
        "definition": (
            "Lead 1. WIS (%) by history read at the issue (half-hours); contrasts a - b in WIS "
            "points with 95% intervals. Comparators drawn at the history their inputs span: "
            "weekly analogue 2,688 (8 weeks), LightGBM long-history 17,472 (52 weeks)."
        ),
        "wis": {
            F.name(k, history=True): r2(wis[k]) for keys in F.CONTEXT_LINES.values() for k in keys
        },
        "comparators_wis": {F.name(k): r2(wis[k]) for k in F.COMPARATOR_HISTORY},
        "contrasts": {},
    }
    for a, b in [
        ("large_c32768_none", "large_c8192_none"),
        ("large_c8192_none", "large_c672_none"),
        ("large_c32768_none", "large_c672_none"),
        ("large_c32768_none", "base_c32768_none"),
        ("large_c8192_none", "chronos2_c8192_none"),
        ("large_c672_none", "chronos2_c672_none"),
        ("chronos2_c8192_none", "chronos2_c672_none"),
        ("large_c8192_none", "lgb_long"),
        ("large_c672_none", "lgb_long"),
        ("base_c32768_none", "lgb_long"),
        ("chronos2_c8192_none", "lgb_long"),
    ]:
        out["contrasts"][f"{F.name(a, True)} minus {F.name(b, True)}"] = pair(pairs, a, b, 1)
    return out


def panel_d(pairs):
    sp = F.site_pairs()
    out = {
        "definition": (
            "Per site: Chronos-3 Large (32,768) minus LightGBM with long-history features, mean "
            "site-scaled WIS difference (points); 95% per-site interval from the same 14-day block "
            "bootstrap draws applied to the site's own blocks. Negative = Chronos-3 Large better."
        )
    }
    for lead in F.LEADS:
        d = sp[sp.lead.eq(lead)]
        if d.empty:
            continue
        block = {
            "equal_site_mean": pair(pairs, F.REFERENCE, F.SITE_RIVAL, lead),
            "sites": int(len(d)),
            "sites_better": int((d.change < 0).sum()),
            "sites_interval_below_zero": int((d.hi < 0).sum()),
            "sites_interval_above_zero": int((d.lo > 0).sum()),
            "median": r2(d.change.median()),
            "range": [r2(d.change.min()), r2(d.change.max())],
            "by_group": {
                g: {
                    "sites": int(len(p)),
                    "sites_better": int((p.change < 0).sum()),
                    "median": r2(p.change.median()),
                    "mean": r2(p.change.mean()),
                }
                for g, p in d.groupby("group")
            },
            "three_largest_gains_site_index": d.nsmallest(3, "change").site.astype(int).tolist(),
        }
        out[f"d{lead:02d}"] = block
    out["note"] = "The anonymous index orders sites by pre-test mean import (77 = largest)."
    return out


def panel_e(s):
    r = F.reliability()
    lead1 = s[s.lead.eq(1)].set_index("model")
    out = {
        "definition": (
            "Lead 1, pooled over 1,199,016 scored half-hours: share (%) of outcomes at or below "
            "each quantile; deviation = share - level (points; positive = quantile too high). "
            "central90 = share below q0.95 - share below q0.05; cover80 = the scorer's coverage."
        )
    }
    for key in F.MODEL_ORDER:
        part = r[r.model.eq(key)].set_index("level")
        if part.empty:
            continue
        dev = part.share_pct - part.nominal_pct
        out[F.name(key, history=True)] = {
            "deviation_by_level": {f"{lv:.2f}": r2(v) for lv, v in dev.items()},
            "share_below_q05": r2(part.share_pct[0.05]),
            "share_below_q95": r2(part.share_pct[0.95]),
            "central90_pct": r2(part.share_pct[0.95] - part.share_pct[0.05]),
            "cover80_pct": r2(lead1.cover80.get(key, np.nan)),
            "max_abs_deviation": r2(dev.abs().max()),
            "interval_halfwidth_range": [
                r2(((part.hi - part.lo) / 2).min()),
                r2(((part.hi - part.lo) / 2).max()),
            ],
        }
    drawn = r[r.model.isin(F.RELIABILITY)]
    half = (drawn.hi - drawn.lo) / 2
    out["drawn_models_interval_halfwidth_range"] = [r2(half.min()), r2(half.max())]
    return out


def table_block(pairs):
    import table1

    wis1 = F.score_grid("wis")[1].to_dict()
    chosen = table1.comparators(wis1)
    return {
        "definition": (
            "Final block of Table 1: Chronos-3 Large minus the trained and the statistical model "
            "with the lowest one-day WIS among those that exist (rule in table1.py)."
        ),
        "comparators": [F.name(k) for k in chosen],
        "contrasts": {
            F.name(k): {f"d{lead:02d}": pair(pairs, F.REFERENCE, k, lead) for lead in F.LEADS}
            for k in chosen
        },
    }


def main():
    F.check_fresh()
    m = F.manifest()
    s = F.summary()
    pairs = F.pairs()
    missing = {lead: [F.name(k, history=True) for k in keys] for lead, keys in m["missing"].items()}
    numbers = {
        "about": (
            "Figure 2 and Table 1 numbers. Site-scaled WIS/CRPS in % of the site's training-period "
            "mean import (1 June 2023 to 30 March 2025), sites weighted equally; differences a - b "
            "in points (negative = a better); 95% intervals from 14-day block bootstrap (3,999 "
            "draws). Source: figures/fig2_scores (v2 scorer)."
        ),
        "score_tables_written_utc": m["written_utc"],
        "check_against_scores_csv": m["check_against_scores_csv"],
        "missing": missing,
        "files_not_used": m["files_not_used"],
        "skipped_wrong_length": m["skipped_wrong_length"],
        "sample": sample_block(m),
        "panel_a_example": panel_a(),
        "panel_b_and_table_ladder": ladder_block(s),
        "large_minus_each_model": contrasts_block(pairs),
        "panel_c_history": panel_c(pairs),
        "panel_d_sites": panel_d(pairs),
        "panel_e_reliability": panel_e(s),
        "table1_contrast_block": table_block(pairs),
    }
    path = P.FIG / "fig2_numbers.json"
    path.write_text(json.dumps(numbers, indent=1))
    print("wrote", path)
    print("missing:", json.dumps(missing))


if __name__ == "__main__":
    main()
