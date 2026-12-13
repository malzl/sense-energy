"""Re-score the frozen holiday forecasts and their working-week regression with CRPS.

Run from the project root using the project environment. Only aggregate outputs and
anonymous scatter coordinates are written. No estimation of load models is required.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from advance import contrast  # noqa: E402
from common import MEDIAN, OUT, load_panel, target_index  # noqa: E402
from score import Panel, crps13, test_cases  # noqa: E402

DRAWS = 3999
SEED = 413


def write(df, name):
    df.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10g")
    return df


def events(a, roster):
    c = pd.read_parquet(OUT / "inputs/events.parquet")
    assert not c.clock_change.any()
    assert not c.duplicated(["j", "day"]).any()
    assert c.lead.eq(1).all()
    j = c.j.to_numpy()
    r = roster.set_index("j").reindex(j)
    assert np.array_equal(c.site, r.site)
    c["trust"] = r.trust.to_numpy()
    c["group_site"] = np.where(r.inpatient, "inpatient", "non-inpatient")
    y = a["y"][target_index(c), j[:, None]].astype(float)
    obs = np.isfinite(y)
    assert np.array_equal(obs.sum(1), c.observed)
    scale = r.scale_kwh.to_numpy()
    c["scale"] = scale
    # A site-day receives the mean loss over the original observations on that date.
    for model, label in [
        ("large_c32768_none", "baseline"),
        ("large_c32768_flag", "calendar"),
        ("large_c32768_flag14", "mask"),
        ("large_c672_none", "short_base"),
        ("large_c672_flag", "short_cal"),
        ("large_c8192_none", "mid_base"),
        ("large_c8192_flag", "mid_cal"),
        ("chronos2_c672_none", "c2_short_base"),
        ("chronos2_c672_flag", "c2_short_cal"),
        ("chronos2_c8192_none", "c2_mid_base"),
        ("chronos2_c8192_flag", "c2_mid_cal"),
        ("base_c32768_none", "base_model_base"),
        ("base_c32768_flag", "base_model_cal"),
    ]:
        q = np.load(OUT / f"forecasts/events_d01/{model}.npy", mmap_mode="r")
        assert (
            q.shape == (*obs.shape, 13) and np.isfinite(q).all() and (np.diff(q, axis=2) >= 0).all()
        )
        scores = np.zeros_like(y)
        scores[obs] = crps13(y[obs], q[obs].astype(float))
        n = np.where(obs.sum(1) > 0, obs.sum(1), np.nan)
        c[label] = 100 * scores.sum(1) / n / scale
        if label in ("baseline", "calendar"):
            c[label + "_bias"] = 100 * np.nansum(q[:, :, MEDIAN] - y, 1) / n / scale
    c["change"] = c.calendar - c.baseline
    c["bias_change"] = c.calendar_bias - c.baseline_bias
    c = c[c.observed.gt(0)].copy()
    assert c.change.notna().all()
    return c


def dates(c):
    return c.groupby(["period", "day"], as_index=False).agg(
        split=("split", "first"),
        cases=("j", "size"),
        slots=("observed", "sum"),
        baseline=("baseline", "mean"),
        calendar=("calendar", "mean"),
        baseline_bias=("baseline_bias", "mean"),
        calendar_bias=("calendar_bias", "mean"),
        bias_change=("bias_change", "mean"),
        change=("change", "mean"),
    )


def stats(c):
    # Draw entire periods, then average the individual dates of the sampled periods.
    d = dates(c)
    p = d.groupby("period").change.agg(["sum", "size"])
    n = len(p)
    draw = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    total, size = p.to_numpy()[draw].sum(axis=1).T
    lo, hi = np.quantile(total / size, [0.025, 0.975])
    leave = (p["sum"].sum() - p["sum"]) / (len(d) - p["size"])
    good = int((p["sum"] < 0).sum())
    untied = int((p["sum"] != 0).sum())
    return dict(
        cases=len(c),
        slots=int(c.observed.sum()),
        sites=c.j.nunique(),
        dates=len(d),
        better_dates=(d.change < 0).sum(),
        tied_dates=(d.change == 0).sum(),
        periods=n,
        better_periods=good,
        p_sign=binomtest(good, untied).pvalue if untied else np.nan,
        baseline=d.baseline.mean(),
        calendar=d.calendar.mean(),
        change=d.change.mean(),
        lo=lo,
        hi=hi,
        omit_min=leave.min(),
        omit_max=leave.max(),
        baseline_bias=d.baseline_bias.mean(),
        calendar_bias=d.calendar_bias.mean(),
        bias_change=d.bias_change.mean(),
    )


def holiday(c):
    h = c[c.group == "holiday"].copy()
    out = dates(h).sort_values("day").reset_index(drop=True)
    out["x"] = out.index + out.split.eq("dev").astype(int)
    write(out, "fig3a_holiday_dates_data")
    controls = pd.concat(
        [dates(c[c.group.eq(g)]).assign(group=g) for g in ["after", "placebo"]]
    ).sort_values("day")
    write(controls, "calendar_controls")
    assert len(out) == 29 and len(h) == 2141
    rows = []
    for period, mask in [
        ("earlier", c.split.eq("confirm")),
        ("later", c.split.eq("dev")),
        ("all", c.day.notna()),
    ]:
        for group in ("holiday", "after", "placebo"):
            part = c[mask & c.group.eq(group)]
            rows.append(dict(period=period, group=group, **stats(part)))
    tab = write(pd.DataFrame(rows), "calendar_contrasts")
    ref = pd.read_csv(OUT / "advance/contrasts.csv").query('test=="H1"')
    np.testing.assert_allclose(tab.baseline_bias, ref.b_bias, atol=1e-6)
    np.testing.assert_allclose(tab.calendar_bias, ref.a_bias, atol=1e-6)
    print(tab.round(6).to_string(index=False))
    print(out[out.change.gt(0) | out.day.eq("2023-05-01")].to_string(index=False))
    return h


def regression(h, a):
    h = h.copy()
    h["contrast"] = contrast(h, a, zip(h.j, h["last"], strict=True))
    h = h.dropna(subset=["contrast"]).copy()
    assert len(h) == 2140
    h["gain"] = -h.change
    site = h.groupby("j").agg(
        group=("group_site", "first"),
        contrast=("contrast", "mean"),
        change=("change", "mean"),
        cases=("gain", "size"),
    )
    site["contrast_pct"] = 100 * site.contrast
    # Resample the original case-weighted fit over holiday periods via sufficient statistics.
    p = (
        h.assign(xx=h.contrast**2, xy=h.contrast * h.gain)
        .groupby("period", sort=False)
        .agg(
            n=("contrast", "size"),
            x=("contrast", "sum"),
            y=("gain", "sum"),
            xx=("xx", "sum"),
            xy=("xy", "sum"),
        )
    )
    draw = np.random.default_rng(SEED).integers(len(p), size=(DRAWS, len(p)))
    n, x, y, xx, xy = p.to_numpy()[draw].sum(axis=1).T
    slopes = (n * xy - x * y) / (n * xx - x * x)
    lo, hi = np.quantile(slopes, [0.025, 0.975])
    b, m = np.linalg.lstsq(np.c_[np.ones(len(h)), h.contrast], h.gain, rcond=None)[0]
    fit = dict(
        cases=len(h),
        sites=len(site),
        trusts=h.trust.nunique(),
        dates=h.day.nunique(),
        periods=len(p),
        min_cases=site.cases.min(),
        max_cases=site.cases.max(),
        intercept_gain=b,
        slope_gain=m,
        slope_lo=lo,
        slope_hi=hi,
        spearman_change=site.change.corr(site.contrast, method="spearman"),
    )
    write(pd.DataFrame([fit]), "calendar_regression")
    # Only plotted coordinates and the broad inpatient grouping leave this script.
    write(
        site[["group", "contrast_pct", "change"]].sort_values(["group", "contrast_pct"]),
        "fig3d_working_week_data",
    )
    print(fit)
    print(
        site.groupby("group").agg(
            cases=("cases", "sum"), sites=("cases", "size"), change=("change", "median")
        )
    )
    print("ranges", site[["contrast_pct", "change"]].agg(["min", "max"]))
    return h


def transfer(h, method):
    rows = []
    for trust in sorted(h.trust.unique()):
        train = h.trust.ne(trust)
        test = ~train
        if method == "early_to_late":
            train &= h.split.eq("confirm")
            test &= h.split.eq("dev")
        if method == "expanding":
            test &= h.day.ge("2024-01-01")
        for day, g in h.loc[test].groupby("day"):
            fit = train.copy()
            if method == "expanding":
                fit &= (
                    h.day.to_numpy(dtype="datetime64[D]")
                    < np.datetime64(day, "D") - np.timedelta64(1, "D")
                ) & h.period.ne(g.period.iloc[0])
            tr = h.loc[fit]
            b, m = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr.contrast], tr.gain, rcond=None)[0]
            rows.append(
                g.assign(
                    mse_const=(g.gain - tr.gain.mean()) ** 2,
                    mse_week=(g.gain - b - m * g.contrast) ** 2,
                )
            )
    t = pd.concat(rows)
    if method == "early_to_late":
        omitted = []
        # A trust observed in only one period disappears when that period is removed.
        eligible = t.groupby("trust").period.nunique()
        common = eligible[eligible.ge(2)].index
        for period in ["none", *t.period.unique()]:
            subset = t[t.period.ne(period)]
            err = subset.groupby("trust")[["mse_const", "mse_week"]].mean()
            fixed = err.loc[common]
            omitted.append(
                dict(
                    omitted=period,
                    cases=len(subset),
                    days=subset.day.nunique(),
                    trusts=len(err),
                    trusts_better=(err.mse_const > err.mse_week).sum(),
                    reduction_pct=100 * (1 - err.mse_week.mean() / err.mse_const.mean()),
                    fixed_trusts=len(fixed),
                    fixed_reduction_pct=100 * (1 - fixed.mse_week.mean() / fixed.mse_const.mean()),
                )
            )
        write(pd.DataFrame(omitted), "calendar_transfer_omit")
    errors = t.groupby("trust")[["mse_const", "mse_week"]].mean()
    return dict(
        method=method,
        cases=len(t),
        dates=t.day.nunique(),
        periods=t.period.nunique(),
        trusts=len(errors),
        trusts_better=(errors.mse_const > errors.mse_week).sum(),
        **errors.mean().to_dict(),
        reduction_pct=100 * (1 - errors.mse_week.mean() / errors.mse_const.mean()),
    )


def main():
    a, r = load_panel()
    c = events(a, r)
    h = holiday(c)
    subset = regression(h, a)
    tests = [transfer(subset, how) for how in ["all_dates", "early_to_late", "expanding"]]
    print(write(pd.DataFrame(tests), "calendar_transfer").to_string(index=False))
    history_contrasts(h, a)
    ordinary_days(a, r)


def history_contrasts(h, a):
    h = h.copy()
    last = h["last"].to_numpy() + 1
    # Count every prior marked half-hour actually in the model history. This includes
    # the partial Christmas Day available by 16:30 before a Boxing Day forecast.
    flags = np.r_[0, np.cumsum(a["holiday"] > 0)]

    def count(cap):
        return flags[last] - flags[last - np.minimum(h.history.to_numpy(), cap)]

    now = count(32768) > 0
    early = h.split.eq("confirm")
    lag = np.array(
        [
            np.nanmean(a["y"][max(0, k - 12 * 336) : k, j].astype(float))
            for k, j in zip(last, h.j, strict=True)
        ]
    )
    old = h.scale.to_numpy()
    rows = []

    def add(name, mask, with_score, without_score):
        part = h[mask].copy()
        part["baseline"] = without_score[mask]
        part["calendar"] = with_score[mask]
        part["change"] = part.calendar - part.baseline
        info = stats(part)
        info = {k: v for k, v in info.items() if "bias" not in k}
        rows.append(dict(contrast=name, **info))

    full = h.history.ge(32768)
    add("earlier_lag_scale", early, h.calendar * old / lag, h.baseline * old / lag)
    add("earlier_full_history", early & full, h.calendar, h.baseline)
    add("earlier_model_cutoff", early & h.day.gt("2025-01-15"), h.calendar, h.baseline)
    add("earlier_guard", early, h.calendar.where(now, h.baseline), h.baseline)
    add("older_labels_removed_vs_calendar", h.day.notna(), h["mask"], h.calendar)
    for k, context, base, calendar in [
        ("short", 672, h.short_base, h.short_cal),
        ("medium", 8192, h.mid_base, h.mid_cal),
        ("long", 32768, h.baseline, h.calendar),
        ("masked", 672, h.baseline, h["mask"]),
        ("chronos2_short", 672, h.c2_short_base, h.c2_short_cal),
        ("chronos2_medium", 8192, h.c2_mid_base, h.c2_mid_cal),
        ("base", 32768, h.base_model_base, h.base_model_cal),
    ]:
        add(k + "_full_history", full, calendar, base)
        for tag, mask in [("prior", count(context) > 0), ("no_prior", count(context) == 0)]:
            if h.day[mask].nunique() >= 2:
                add(k + "_" + tag, mask, calendar, base)
    tab = write(pd.DataFrame(rows), "calendar_history")
    print(
        tab.iloc[:10][
            [
                "contrast",
                "cases",
                "dates",
                "better_dates",
                "baseline",
                "calendar",
                "change",
                "lo",
                "hi",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    good = h.day.eq("2023-04-07")
    g = (
        h[good]
        .groupby(now[good])
        .agg(
            cases=("j", "size"),
            baseline=("baseline", "mean"),
            calendar=("calendar", "mean"),
            change=("change", "mean"),
        )
    )
    write(g.rename_axis("prior_holiday").reset_index(), "calendar_good_friday")
    print(g)


def ordinary_days(a, r):
    c = test_cases(1)
    main = Panel(c, a, r)
    qdir = OUT / "forecasts/d01"

    def losses(name):
        q = np.load(qdir / f"large_c32768_{name}.npy", mmap_mode="r")
        assert q.shape == (len(c), 48, 13)
        return crps13(main.y, q[main.mask].astype(float))

    va, vb = losses("none"), losses("flag")
    hol = c.holiday.to_numpy()
    issue = a["holiday"][c["last"].to_numpy()] > 0
    rows = []
    for group, mask in [
        ("ordinary", ~hol),
        ("ordinary_excluding_holiday_issue", ~hol & ~issue),
        ("all", np.ones(len(c), bool)),
    ]:
        panel = Panel(c[mask].reset_index(drop=True), a, r)
        sel = mask[main.case]
        assert np.array_equal(panel.y, main.y[sel])
        for method in ["calendar", "holiday_switch"] if group == "all" else ["calendar"]:
            other = vb if method == "calendar" else np.where(hol[main.case], vb, va)
            rows.append(
                dict(
                    group=group,
                    method=method,
                    days=len(np.unique(panel.day)),
                    cases=len(np.unique(panel.case)),
                    slots=len(panel.y),
                    holiday_issue_cases=issue[mask][np.unique(panel.case)].sum(),
                    baseline=panel.scaled(va[sel]),
                    alternate=panel.scaled(other[sel]),
                    **panel.paired(other[sel], va[sel]),
                )
            )
    print(write(pd.DataFrame(rows), "calendar_everyday").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
