"""Data for the first proof of Figure 6 (brief ``../forecasting.md``, section 3).

    nice -n 19 .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure6/fig6_data.py

Only archived forecasts and scores; no model is fitted and no forecast is made. Every score is
recomputed from the frozen arrays with the archive's ``crps13`` (13 levels, linear quantile
function, constant tails) and checked against the published tables. A gain is the reference
CRPS minus the new CRPS in percentage points of the site's estimation-period mean half-hourly
import; positive favours the added input. Each sign is checked against both underlying scores.

Writes anonymous files to ``data/`` (no site, trust, roster key, location, raw panel or cache):
- ``fig6a_dates.csv``: 29 weekday bank holidays, mean CRPS of Chronos-3 Large with meter history
  only and with the holiday calendar (equal-site mean per date), gain, sites scored;
- ``fig6a_summary.csv``: mean gain with 95 % intervals for the 22 earlier holidays, the 7 test
  holidays (holiday periods resampled, 3,999 draws, seed 413, as the calendar study) and the
  333 ordinary test days (common 14-day calendar blocks across sites, 3,999 draws);
- ``fig6b_sites.csv``: one row per site and sample (29 holidays; 7 test holidays): service
  group, mean weekend reduction in daytime demand over the preceding 12 weeks, mean holiday gain,
  number of holidays (repeated observations of the site); rows sorted, not in roster order;
- ``fig6b_fits.csv``: line fits and slope intervals (holiday periods resampled; sites resampled
  with all their holidays, which accounts for repeated site observations);
- ``fig6c_sites.csv``: per-site gains from replacing typical by issued temperature, four pairs;
- ``fig6c_summary.csv``: the pairs with dates, sites, both mean scores, gain, 95 % interval
  (common 14-day blocks across sites, 3,999 draws, seed 413) and sites improved;
- ``fig6_checks.json``: the step sequence 8.60, 8.49, 8.45, 7.95 and the brief's other numbers.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
V2 = ROOT / "code/scripts/hospital_forecast_v2"
CAL = ROOT / "results/papers/clinical_forecasting/calendar"
for _p in (V2, CAL):
    sys.path.insert(0, str(_p))

import calendar_scores as cs  # noqa: E402
from advance import contrast  # noqa: E402
from common import OUT, load_panel  # noqa: E402
from score import DRAWS, Panel, test_cases  # noqa: E402

DATA = HERE / "data"
SEED = 413
FC = OUT / "forecasts"
PROFILES = HERE.parents[1]


def groups3(roster):
    g = np.where(
        roster.acute, "acute", np.where(roster.inpatient, "other inpatient", "other clinical")
    )
    assert pd.Series(g).value_counts().to_dict() == {
        "other clinical": 40,
        "other inpatient": 26,
        "acute": 11,
    }
    return pd.Series(g, index=roster.j.to_numpy())


# --------------------------------------------------------------------------- holidays (a, b)


def period_draws(d, value):
    """Period resampling of calendar_scores.stats: periods with replacement, mean over dates."""
    p = d.groupby("period")[value].agg(["sum", "size"])
    n = len(p)
    draw = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    total, size = p.to_numpy()[draw].sum(axis=1).T
    return total / size


def holidays(a, roster, checks):
    c = cs.events(a, roster)
    h = c[c.group.eq("holiday")].copy()
    d = cs.dates(h).sort_values("day").reset_index(drop=True)
    ref = pd.read_csv(CAL / "fig3a_holiday_dates_data.csv")
    assert len(d) == 29 and (d.day.astype(str).str[:10] == ref.day).all()
    for k in ("baseline", "calendar", "change"):
        np.testing.assert_allclose(d[k], ref[k], rtol=1e-8)
    # change is calendar minus history only (new minus reference): flip and check.
    d["gain"] = d.baseline - d.calendar
    np.testing.assert_allclose(d.gain, -d.change, atol=1e-12)
    d["sample"] = np.where(d.split.eq("dev"), "test", "earlier")
    assert d["sample"].value_counts().to_dict() == {"earlier": 22, "test": 7}

    rows = []
    published = (
        pd.read_csv(CAL / "calendar_contrasts.csv").query("group == 'holiday'").set_index("period")
    )
    for sample, key in (("earlier", "earlier"), ("test", "later")):
        part = d[d["sample"].eq(sample)]
        st = cs.stats(h[h.split.eq("confirm" if sample == "earlier" else "dev")])
        pub = published.loc[key]
        assert (
            np.isclose(st["change"], pub.change)
            and np.isclose(st["lo"], pub.lo)
            and np.isclose(st["hi"], pub.hi)
        )
        gain_draws = -period_draws(part, "change")
        rel_draws = 1 - period_draws(part, "calendar") / period_draws(part, "baseline")
        rows.append(
            dict(
                sample=f"{sample} holidays",
                dates=len(part),
                periods=part.period.nunique(),
                site_days=int(part.cases.sum()),
                reference_crps=part.baseline.mean(),
                new_crps=part.calendar.mean(),
                gain=part.gain.mean(),
                lo=-st["hi"],
                hi=-st["lo"],
                dates_improved=int((part.gain > 0).sum()),
                relative_reduction_pct=100 * (1 - part.calendar.mean() / part.baseline.mean()),
                relative_lo=100 * np.quantile(rel_draws, 0.025),
                relative_hi=100 * np.quantile(rel_draws, 0.975),
                mean_of_date_relative_pct=100 * (1 - part.calendar / part.baseline).mean(),
                interval="holiday periods resampled, 3,999 draws",
            )
        )
        np.testing.assert_allclose(np.quantile(gain_draws, [0.025, 0.975]), [-st["hi"], -st["lo"]])

    # Ordinary test days: dense scoring as calendar_scores.ordinary_days, gain = none - flag.
    t = test_cases(1)
    ordinary = t[~t.holiday.to_numpy()].reset_index(drop=True)
    sel = ~t.holiday.to_numpy()
    p = Panel(ordinary, a, roster)
    q0 = np.load(FC / "d01/large_c32768_none.npy", mmap_mode="r")[sel]
    q1 = np.load(FC / "d01/large_c32768_flag.npy", mmap_mode="r")[sel]
    l0, l1 = p.losses(q0)["crps"], p.losses(q1)["crps"]
    r = p.paired(l0, l1)  # history only minus calendar: positive favours the calendar
    scale = pd.Series(p.scale).groupby(p.site).first().reindex(p.sites).to_numpy()
    improved = int((100 * p.site_means(l0 - l1) / scale > 0).sum())
    pub = (
        pd.read_csv(CAL / "calendar_everyday.csv")
        .query("group == 'ordinary' and method == 'calendar'")
        .iloc[0]
    )
    assert (
        np.isclose(r["change"], -pub.change)
        and np.isclose(r["lo"], -pub.hi)
        and np.isclose(r["hi"], -pub.lo)
    )
    assert np.isclose(p.scaled(l0), pub.baseline) and np.isclose(p.scaled(l1), pub.alternate)
    assert len(np.unique(p.case)) == pub.cases and len(np.unique(p.day)) == pub.days
    assert improved == pub.sites_better  # published as calendar minus history < 0
    rows.append(
        dict(
            sample="ordinary test days",
            dates=len(np.unique(p.day)),
            periods=np.nan,
            site_days=len(np.unique(p.case)),
            reference_crps=p.scaled(l0),
            new_crps=p.scaled(l1),
            gain=r["change"],
            lo=r["lo"],
            hi=r["hi"],
            dates_improved=np.nan,
            relative_reduction_pct=100 * (1 - p.scaled(l1) / p.scaled(l0)),
            relative_lo=np.nan,
            relative_hi=np.nan,
            mean_of_date_relative_pct=np.nan,
            interval="common 14-day calendar blocks across sites, 3,999 draws",
            sites_improved=improved,
        )
    )
    summary = pd.DataFrame(rows)
    d[["day", "sample", "period", "cases", "baseline", "calendar", "gain"]].rename(
        columns={
            "cases": "sites_scored",
            "baseline": "history_only_crps",
            "calendar": "with_calendar_crps",
        }
    ).assign(day=lambda x: x.day.astype(str).str[:10]).to_csv(
        DATA / "fig6a_dates.csv", index=False, float_format="%.6g"
    )
    summary.to_csv(DATA / "fig6a_summary.csv", index=False, float_format="%.6g")
    test = summary.iloc[1]
    checks["a"] = dict(
        test_relative_reduction_pct=test.relative_reduction_pct,
        test_mean_of_date_relative_pct=test.mean_of_date_relative_pct,
        brief_39_pct=bool(round(test.relative_reduction_pct) == 39),
        test_dates_improved=int(test.dates_improved),
        earlier_dates_improved=int(summary.iloc[0].dates_improved),
        ordinary_gain=float(summary.iloc[2].gain),
    )
    return h


def ols(x, y):
    b, m = np.linalg.lstsq(np.c_[np.ones(len(x)), x], y, rcond=None)[0]
    return b, m


def weekend(h, a, groups, checks):
    h = h.copy()
    h["contrast"] = contrast(h, a, zip(h.j, h["last"], strict=True))
    h = h.dropna(subset=["contrast"]).copy()
    assert len(h) == 2140
    h["gain"] = -h.change
    np.testing.assert_allclose(h.gain, h.baseline - h.calendar, atol=1e-12)
    pub = pd.read_csv(CAL / "calendar_regression.csv").iloc[0]
    rng = np.random.default_rng(SEED)
    sites, fits = [], []
    for sample, part in (("29 holidays", h), ("7 test holidays", h[h.split.eq("dev")])):
        site = part.groupby("j").agg(
            contrast=("contrast", "mean"), gain=("gain", "mean"), holidays=("gain", "size")
        )
        site["group"] = groups.reindex(site.index).to_numpy()
        b, m = ols(part.contrast.to_numpy(), part.gain.to_numpy())
        # Holiday periods resampled with the case-weighted fit (sufficient statistics, as the study).
        stat = (
            part.assign(xx=part.contrast**2, xy=part.contrast * part.gain)
            .groupby("period", sort=False)
            .agg(
                n=("contrast", "size"),
                x=("contrast", "sum"),
                y=("gain", "sum"),
                xx=("xx", "sum"),
                xy=("xy", "sum"),
            )
        )
        draw = np.random.default_rng(SEED).integers(len(stat), size=(DRAWS, len(stat)))
        n, x, y, xx, xy = stat.to_numpy()[draw].sum(axis=1).T
        with np.errstate(invalid="ignore", divide="ignore"):
            period_slopes = (n * xy - x * y) / (n * xx - x * x)
        period_slopes = period_slopes[np.isfinite(period_slopes)]
        # Sites resampled with all their holidays: allows for repeated observations of a site.
        js = site.index.to_numpy()
        by_site = {j: g for j, g in part.groupby("j")}
        cluster = []
        for _ in range(DRAWS):
            pick = rng.choice(js, size=len(js), replace=True)
            g = pd.concat([by_site[j] for j in pick])
            cluster.append(ols(g.contrast.to_numpy(), g.gain.to_numpy())[1])
        cluster = np.array(cluster)
        sb, sm = ols(site.contrast.to_numpy(), site.gain.to_numpy())
        if sample == "29 holidays":
            assert np.isclose(m, pub.slope_gain) and np.isclose(b, pub.intercept_gain)
            lo, hi = np.quantile(period_slopes, [0.025, 0.975])
            assert np.isclose(lo, pub.slope_lo) and np.isclose(hi, pub.slope_hi)
            fig3d = (
                pd.read_csv(CAL / "fig3d_working_week_data.csv")
                .sort_values("contrast_pct")
                .reset_index(drop=True)
            )
            mine = site.sort_values("contrast").reset_index(drop=True)
            np.testing.assert_allclose(mine.contrast * 100, fig3d.contrast_pct, rtol=1e-8)
            np.testing.assert_allclose(-mine.gain, fig3d.change, rtol=1e-8, atol=1e-10)
        x0, x1 = part.contrast.min(), part.contrast.max()
        fits.append(
            dict(
                sample=sample,
                site_days=len(part),
                sites=len(site),
                dates=part.day.nunique(),
                periods=part.period.nunique(),
                min_holidays_per_site=int(site.holidays.min()),
                max_holidays_per_site=int(site.holidays.max()),
                slope_per_10_points=m / 10,
                intercept=b,
                period_lo=np.quantile(period_slopes, 0.025) / 10,
                period_hi=np.quantile(period_slopes, 0.975) / 10,
                period_draws=len(period_slopes),
                site_lo=np.quantile(cluster, 0.025) / 10,
                site_hi=np.quantile(cluster, 0.975) / 10,
                site_mean_slope_per_10_points=sm / 10,
                spearman_site_means=site.contrast.corr(site.gain, method="spearman"),
                line_x0_pct=100 * x0,
                line_x1_pct=100 * x1,
                line_y0=b + m * x0,
                line_y1=b + m * x1,
            )
        )
        out = site.assign(sample=sample, weekend_reduction_pct=100 * site.contrast)
        sites.append(out[["sample", "group", "weekend_reduction_pct", "gain", "holidays"]])
    s = pd.concat(sites).sort_values(["sample", "group", "weekend_reduction_pct"])
    s.to_csv(DATA / "fig6b_sites.csv", index=False, float_format="%.6g")
    f = pd.DataFrame(fits)
    f.to_csv(DATA / "fig6b_fits.csv", index=False, float_format="%.6g")
    checks["b"] = f.set_index("sample")[
        ["slope_per_10_points", "period_lo", "period_hi", "site_lo", "site_hi"]
    ].to_dict("index")


# --------------------------------------------------------------------------- weather (c)


def weather(a, roster, checks):
    t = test_cases(1)
    pt = Panel(t, a, roster)
    conf = pd.read_parquet(OUT / "inputs/confirm.parquet")
    conf = conf[conf.lead.eq(1)].reset_index(drop=True)
    pc = Panel(conf, a, roster)
    assert len(pt.y) == 1199016 and len(np.unique(pt.day)) == 340

    def loss(panel, folder, name):
        q = np.load(FC / folder / f"{name}.npy", mmap_mode="r")
        assert q.shape[0] == len(panel.mask)
        return panel.losses(q)["crps"]

    L = {
        m: loss(pt, "d01", m)
        for m in [
            "large_c32768_none",
            "large_c32768_flag",
            "large_c32768_tempclim",
            "large_c32768_temp",
            "lgb_long",
            "lgb_long_tempclim",
            "lgb_long_temp",
            "lgb_long_refit",
            "lgb_long_tempclim_refit",
            "lgb_long_temp_refit",
        ]
    }
    LC = {
        m: loss(pc, "confirm_d01", m)
        for m in ["large_c32768_flag", "large_c32768_tempclim", "large_c32768_temp"]
    }
    score = pd.read_csv(OUT / "scores/scores.csv").query("lead == 1").set_index("model").crps
    for m in (
        "large_c32768_none",
        "large_c32768_flag",
        "large_c32768_temp",
        "lgb_long",
        "lgb_long_refit",
    ):
        assert np.isclose(pt.scaled(L[m]), score[m]), m
    gains = pd.read_csv(PROFILES / "sites/gains.csv").query(
        "dimension == 'all' and subset == 'all'"
    )
    g = gains.set_index(["model", "reference"])
    assert np.isclose(pt.scaled(L["lgb_long_temp"]), g.loc[("lgb_long_temp", "lgb_long"), "crps"])

    def pair(panel, ref, new, label, model, dates_label):
        r = panel.paired(ref, new)  # reference minus new: positive favours the new input
        site_gain = (
            100
            * panel.site_means(ref - new)
            / pd.Series(panel.scale).groupby(panel.site).first().reindex(panel.sites).to_numpy()
        )
        assert np.isclose(site_gain.mean(), r["change"])
        assert np.isclose(panel.scaled(ref) - panel.scaled(new), r["change"])
        return (
            dict(
                comparison=label,
                model=model,
                target_dates=dates_label,
                lead_days=1,
                dates=len(np.unique(panel.day)),
                sites=len(panel.sites),
                half_hours=len(panel.y),
                reference_crps=panel.scaled(ref),
                new_crps=panel.scaled(new),
                gain=r["change"],
                lo=r["lo"],
                hi=r["hi"],
                blocks=r["blocks"],
                draws=r["draws"],
                sites_improved=int((site_gain > 0).sum()),
            ),
            pd.DataFrame(dict(comparison=label, gain=np.sort(site_gain))),
        )

    specs = [
        (
            "chronos_test",
            "Chronos-3 Large",
            "1 Jun 2025-8 May 2026",
            pt,
            L["large_c32768_tempclim"],
            L["large_c32768_temp"],
        ),
        (
            "chronos_earlier",
            "Chronos-3 Large",
            "1 Jun 2024-31 May 2025",
            pc,
            LC["large_c32768_tempclim"],
            LC["large_c32768_temp"],
        ),
        (
            "lightgbm_refit",
            "LightGBM refitted every 28 days",
            "1 Jun 2025-8 May 2026",
            pt,
            L["lgb_long_tempclim_refit"],
            L["lgb_long_temp_refit"],
        ),
        (
            "lightgbm_fixed",
            "LightGBM fitted once",
            "1 Jun 2025-8 May 2026",
            pt,
            L["lgb_long_tempclim"],
            L["lgb_long_temp"],
        ),
    ]
    rows, sites = [], []
    for label, model, dates_label, panel, ref, new in specs:
        row, s = pair(panel, ref, new, label, model, dates_label)
        rows.append(row)
        sites.append(s)
    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "fig6c_summary.csv", index=False, float_format="%.6g")
    pd.concat(sites).to_csv(DATA / "fig6c_sites.csv", index=False, float_format="%.6g")

    # The step sequence of the brief (13 archived levels, same 340 dates and 77 sites).
    seq = {
        m: pt.scaled(L[m])
        for m in (
            "large_c32768_none",
            "large_c32768_flag",
            "large_c32768_tempclim",
            "large_c32768_temp",
        )
    }
    steps = {}
    for ref, new in [
        ("large_c32768_none", "large_c32768_flag"),
        ("large_c32768_flag", "large_c32768_tempclim"),
        ("large_c32768_tempclim", "large_c32768_temp"),
        ("large_c32768_flag", "large_c32768_temp"),
        ("large_c32768_none", "large_c32768_temp"),
        ("lgb_long_temp_refit", "large_c32768_temp"),
    ]:
        r, s = pair(pt, L[ref], L[new], f"{ref}->{new}", "", "")
        steps[f"{ref} -> {new}"] = dict(
            gain=r["gain"], lo=r["lo"], hi=r["hi"], sites_improved=r["sites_improved"]
        )
    weather_notes = {"typical": 8.45, "issued": 7.95, "calendar": 8.49}
    checks["c"] = dict(
        sequence_13_levels={k: round(v, 4) for k, v in seq.items()},
        brief_sequence=[8.60, 8.49, 8.45, 7.95],
        brief_sequence_reproduced=bool(
            np.allclose([round(v, 2) for v in seq.values()], [8.60, 8.49, 8.45, 7.95])
        ),
        weather_notes_match=bool(
            all(
                np.isclose(round(seq[k], 2), v)
                for k, v in zip(
                    ["large_c32768_flag", "large_c32768_tempclim", "large_c32768_temp"],
                    [weather_notes["calendar"], weather_notes["typical"], weather_notes["issued"]],
                    strict=True,
                )
            )
        ),
        relative_reduction_history_to_issued_pct=100
        * (1 - seq["large_c32768_temp"] / seq["large_c32768_none"]),
        steps=steps,
        native_103_level_issued_crps="7.93 (clinical_review/revision/README.md; not recomputed: typical temperature has no 103-level archive)",
        day2_temperature_arms="none archived (lead 2 dropped for GPU time, a recorded protocol deviation in weather.py)",
    )


def main():
    DATA.mkdir(exist_ok=True)
    a, roster = load_panel()
    roster = roster.sort_values("j").reset_index(drop=True)
    groups = groups3(roster)
    checks = {}
    h = holidays(a, roster, checks)
    weekend(h, a, groups, checks)
    weather(a, roster, checks)
    (DATA / "fig6_checks.json").write_text(json.dumps(checks, indent=1, default=float))
    print(json.dumps(checks, indent=1, default=float))


if __name__ == "__main__":
    main()
