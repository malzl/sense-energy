"""Profile-forecast errors by CHP status for Figure 4. No model fits or network calls.

Use completed 16:30 reports. Run on the scoring host with --issues for same-target,
weekday and signed-error diagnostics from local per-issue caches. No site identifiers
or meter records are exported. All differences are descriptive, conditional on sites.
"""

import argparse
import os

import numpy as np
import pandas as pd
from brief_scores import ROOT, observed
from cadence_scores import SITE, path_for
from grid import HALF, PRIV, load
from paper_benchmark import LABELS
from scipy.stats import rankdata
from site_forecasts import expected_counts, read_method
from summarise import B, publish

# isort: split
from estate import load_eric, roster

OUT = ROOT / "24h"
STATES = ("Reported units", "Reported zero", "Unknown")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Bank holiday")
SCORES = ("crps", "mae", "coverage80", "width80", "twcrps95", "event95")
PRIMARY = "large"


def groups(a):
    s = observed().reset_index(drop=True)
    np.testing.assert_array_equal(
        s.group.map({"acute": 0, "other_inpatient": 1, "other_clinical": 2}), a["service"]
    )
    np.testing.assert_array_equal(s.chp.eq(STATES[0]), a["chp"])
    np.testing.assert_array_equal(pd.factorize(s.trust, sort=True)[0], a["trust"])
    masks = {k: s.chp.eq(k).to_numpy() for k in STATES}
    assert [v.sum() for v in masks.values()] == [11, 46, 20]
    assert np.stack(list(masks.values())).sum(0).min() == 1
    assert s.floor_m2.notna().sum() == 62
    tr, te = a["split"][:2]
    train = a["y"][tr:te].astype(float)
    np.testing.assert_allclose(np.nanmean(train, axis=0), a["scale"])
    # Estimation data only. Require a complete ordinary working day for each total.
    assert tr % 48 == te % 48 == 0
    day = np.arange(tr, te, 48)
    use = (a["weekday"][day] < 5) & ~a["holiday"][day].astype(bool)
    total = train.reshape(-1, 48, 77).sum(1)[use]
    assert use.sum() == 424 and np.isfinite(total).sum(0).min() == 151
    cv = 100 * np.nanstd(total, axis=0) / np.nanmean(total, axis=0)
    upper = s.area.eq("Upper").to_numpy(dtype=bool)
    acute = a["service"] == 0
    all_sites = np.ones(77, bool)
    main = {"All": all_sites, **masks}
    check = {
        "Upper area": upper,
        "Acute": acute,
        "Other services": ~acute,
        "All": all_sites,
    }
    for k in ("Lower", "Middle", "Upper", "Missing"):
        main["Area " + k] = s.area.eq(k).to_numpy(dtype=bool)
    for k, subset in list(check.items())[:-1]:
        for state in STATES[:2]:
            main[k + " / " + state] = subset & masks[state]
    for year in ("2024_25", "2025_26"):
        _, e = load_eric(year, roster().sort_values("j"))
        positive = e.chp_elec_output_kwh.gt(0).fillna(False).to_numpy(bool)
        assert not (positive & ~masks[STATES[0]]).any()
        main["Positive output " + year] = positive
    assert [main["Upper area / " + k].sum() for k in STATES[:2]] == [10, 10]
    return s, main, check, cv


def estimate(x, w):
    """Ratios by site, then average. Carry the numerator and denominator separately."""
    assert np.all(x[..., 0].sum(0) > 0)
    z = x.sum(0)
    point = z[:, 1:] / z[:, :1] * 100
    draws = (w @ x.reshape(len(x), -1)).reshape(len(w), *z.shape)
    return point, draws[..., 1:] / draws[..., :1] * 100


def record(prefix, point, draws):
    lo, hi = np.quantile(draws, (0.025, 0.975))
    return {prefix: point, prefix + "_lo95": lo, prefix + "_hi95": hi}


def compare(v, draws, subset, s):
    yes = subset & s.chp.eq(STATES[0]).to_numpy()
    no = subset & s.chp.eq(STATES[1]).to_numpy()
    trusts = s.trust.to_numpy()
    trims = []
    for t in np.unique(trusts[yes | no]):
        keep = trusts != t
        trims.append(v[yes & keep].mean() - v[no & keep].mean())
    return dict(
        sites_units=yes.sum(),
        sites_zero=no.sum(),
        units_mean=v[yes].mean(),
        zero_mean=v[no].mean(),
        **record(
            "difference_pp",
            v[yes].mean() - v[no].mean(),
            draws[:, yes].mean(1) - draws[:, no].mean(1),
        ),
        omit_trust_min=min(trims),
        omit_trust_max=max(trims),
        units_median=np.median(v[yes]),
        zero_median=np.median(v[no]),
    )


def associations(s, groups, cv, change, draws):
    """Audit the cross-site relationship using the same issue blocks and fixed estates."""
    area = s.floor_m2.to_numpy(dtype=float)
    tr = s.trust.to_numpy()
    known = np.isfinite(area)
    tests = [
        ("floor_area", "Reported area", area, known),
        ("weekday_cv", "Reported area", cv, known),
        ("weekday_cv", "All", cv, groups["All"]),
        ("weekday_cv", "Other services", cv, s.group.ne("acute").to_numpy()),
        ("weekday_cv", "Reported zero", cv, groups["Reported zero"]),
    ]
    for metric, name, x, mask in tests:

        def rank_corr(a, b):
            u, v = rankdata(a), rankdata(b, axis=-1)
            u -= u.mean()
            v -= v.mean(axis=-1, keepdims=True)
            return (v @ u) / (np.linalg.norm(u) * np.linalg.norm(v, axis=-1))

        rho = rank_corr(x[mask], change[mask])
        resampled = rank_corr(x[mask], draws[:, mask])
        trims = []
        for trust in np.unique(tr[mask]):
            keep = mask & (tr != trust)
            trims.append(rank_corr(x[keep], change[keep]))
        yield dict(
            feature=metric,
            population=name,
            sites=mask.sum(),
            trusts=s.trust[mask].nunique(),
            **record("spearman", rho, resampled),
            omit_trust_min=min(trims),
            omit_trust_max=max(trims),
        )


def benchmark(a, s, groups, checks, cv, w, counts):
    rows, sensitivity, concentration = [], [], []
    scale = a["scale"]
    # A different denominator is a sensitivity analysis only. It never enters a forecast.
    test_mean = np.nanmean(a["y"][slice(*a["split"][-2:])].astype(float), axis=0)
    thresholds = np.nanquantile(a["y"][slice(*a["split"][:2])], 0.95, axis=0) / scale
    for key in LABELS:
        ref = read_method(SITE / f"{key}_1440.npz", key, a, counts, 1440)
        with np.load(PRIV / "benchmark_tail" / (key + ".npz")) as f:
            for field in ("anchors", "scale", "split", "service"):
                np.testing.assert_array_equal(f[field], a[field])
            np.testing.assert_allclose(f["threshold"], thresholds)
            x = f["totals"]
        assert x.shape == (len(w.T), 77, 7, 7)
        np.testing.assert_array_equal(x[..., 0].sum(0), counts.reshape(77, 7, 48).sum(2))
        for day in range(7):
            v, draws = estimate(x[:, :, day], w)
            truth = ref.loc[ref.lead_window.eq(f"day_{day + 1}")].sort_values("site_j")
            np.testing.assert_allclose(v[:, 0], truth.crps_pct, rtol=2e-6)
            if day == 0:
                v1, draws1 = v, draws
            for name, mask in groups.items():
                pt, boot = v[mask].mean(0), draws[:, mask].mean(1)
                row = dict(
                    method=key,
                    group=name,
                    lead_day=day + 1,
                    sites=mask.sum(),
                    trusts=s.trust[mask].nunique(),
                    forecasts=int(truth.forecasts.to_numpy()[mask].sum()),
                )
                for j, field in enumerate(SCORES):
                    row.update(record(field + "_pct", pt[j], boot[:, j]))
                row.update(
                    record(
                        "increase_pp",
                        pt[0] - v1[mask, 0].mean(),
                        boot[:, 0] - draws1[:, mask, 0].mean(1),
                    )
                )
                row["site_median_increase_pp"] = np.median((v - v1)[mask, 0])
                rows.append(row)
        dv, db = (v - v1)[:, 0], (draws - draws1)[:, :, 0]
        if key == PRIMARY:
            assert np.all(dv > 0)
            private = PRIV / "figure_brief/24h"
            old = pd.read_csv(private / "fig5ab_buildings.csv")
            # Verify against the original shuffled points, retaining the same order locally.
            inds = s.sample(frac=1, random_state=20261222).index
            np.testing.assert_allclose(old.crps_pct, v1[inds, 0], rtol=2e-6)
            np.testing.assert_array_equal(old.chp, s.chp.iloc[inds])
            points = old[["group", "chp"]].copy()
            points["area_group"] = s.area.iloc[inds].to_numpy()
            points["day1_pct"], points["day7_pct"] = v1[inds, 0], v[inds, 0]
            points["increase_pp"] = dv[inds]
            points["earlier_cv_pct"] = cv[inds]
            publish(points, private / "fig4_site_changes.csv")
            ranks = list(associations(s, groups, cv, dv, db))
        for k, m in checks.items():
            sensitivity.append(
                dict(method=key, population=k, measure="day7_minus_day1", **compare(dv, db, m, s))
            )
            if key == PRIMARY:
                for day, y, b in [(1, v1, draws1), (7, v, draws)]:
                    sensitivity.append(
                        dict(
                            method=key,
                            population=k,
                            measure=f"day{day}",
                            **compare(y[:, 0], b[:, :, 0], m, s),
                        )
                    )
                sensitivity.append(
                    dict(
                        method=key,
                        population=k,
                        measure="test_mean_scale",
                        **compare(dv * scale / test_mean, db * scale / test_mean, m, s),
                    )
                )
        if key not in ("large", "base", "c2", "cpu_uni"):
            continue
        assert np.all(db.sum(1) > 0)
        for k in STATES:
            m = groups[k]
            share = 100 * dv[m].sum() / dv.sum()
            share_draw = 100 * db[:, m].sum(1) / db.sum(1)
            concentration.append(
                dict(
                    method=key,
                    group=k,
                    sites=m.sum(),
                    sites_increase=int((dv[m] > 0).sum()),
                    site_share_pct=100 * m.mean(),
                    **record("share_of_increase_pct", share, share_draw),
                )
            )
    return {
        "fig4_lead": rows,
        "fig4_checks": sensitivity,
        "fig4_share": concentration,
        "fig4_associations": ranks,
    }


def issue_checks(a, s, groups, checks, w, counts):
    anchors = a["anchors"]
    ids = (anchors - anchors[0]) // (14 * 48)
    start, stop = a["split"][-2:]
    output, match, weekdays = [], [], []
    for key in ("large", "flag", "temperature", "cpu_uni"):
        day = np.zeros((len(w.T), 77, 7, 5))
        week = np.zeros((len(w.T), 77, 8, 7, 2))
        matched = np.zeros((len(w.T), 77, 3))
        pending = {}
        for b, g in zip(anchors, ids, strict=True):
            with np.load(path_for(key, b, 0)) as f:
                assert f["origin"].item() == b
                np.testing.assert_array_equal(a["split"], f["split"])
                x, e = f["crps"].astype(float), f["residual"].astype(float)
            idx = b + np.arange(336)
            t = idx.clip(max=stop - 1)
            valid = (idx >= start) & (idx < stop) & (a["clock"][t] == a["clock"][b - 1])
            assert (a["utc"][t[valid]] == a["utc"][b] + (idx[valid] - b) * HALF).all()
            ok = (np.isfinite(a["y"][t]) & a["ok"][b] & valid[:, None]).T
            np.testing.assert_array_equal(ok, np.isfinite(x))
            np.testing.assert_array_equal(ok, np.isfinite(e))
            val = np.stack(
                [ok, np.nan_to_num(x), np.nan_to_num(e), e < 0, abs(np.nan_to_num(e))], axis=-1
            )
            day[g] += val.reshape(77, 7, 48, -1).sum(2)
            if key == "large":
                types = np.where(a["holiday"][t], 7, a["weekday"][t])
                for i in np.unique(types):
                    week[g, :, i] += (
                        (val[:, :, :2] * (types == i)[None, :, None]).reshape(77, 7, 48, 2).sum(2)
                    )
            # Same 48 local half-hours predicted 6 days apart. Each target is counted once.
            early = pending.pop(int(b), None)
            if early is not None:
                keep = np.isfinite(early) & ok[:, :48]
                matched[g, :, 0] += keep.sum(1)
                matched[g, :, 1] += np.where(keep, x[:, :48], 0).sum(1)
                matched[g, :, 2] += np.where(keep, early, 0).sum(1)
            pending[int(b) + 288] = x[:, 288:]
            pending = {t: z for t, z in pending.items() if t > b}
        np.testing.assert_array_equal(day[..., 0].sum(0), counts.reshape(77, 7, 48).sum(2))
        ref = read_method(SITE / f"{key}_1440.npz", key, a, counts, 1440)
        for d in range(7):
            v, boot = estimate(day[:, :, d], w)
            truth = ref.loc[ref.lead_window.eq(f"day_{d + 1}")].sort_values("site_j")
            for j, label in [(0, "crps_pct"), (1, "bias_pct"), (3, "mae_pct")]:
                np.testing.assert_allclose(v[:, j], truth[label], atol=2e-5)
            for k, mask in groups.items():
                row = dict(method=key, group=k, lead_day=d + 1, sites=mask.sum())
                for j, label in enumerate(
                    ["crps_pct", "median_minus_observed_pct", "above_median_pct", "mae_pct"]
                ):
                    row.update(record(label, v[mask, j].mean(), boot[:, mask, j].mean(1)))
                output.append(row)
        v, boot = estimate(matched, w)
        dv, db = v[:, 1] - v[:, 0], boot[:, :, 1] - boot[:, :, 0]
        for k, sub in checks.items():
            mask = sub & ~s.chp.eq("Unknown").to_numpy()
            match.append(
                dict(
                    method=key,
                    population=k,
                    matched_known=int(matched[:, mask, 0].sum()),
                    matched_all_sites=int(matched[..., 0].sum()),
                    **compare(dv, db, sub, s),
                )
            )
        if key == "large":
            np.testing.assert_allclose(week.sum(2), day[..., :2])
            for i, weekday in enumerate(DAYS):
                for d in range(7):
                    y = week[:, :, i, d]
                    v, boot = estimate(y, w)
                    for k in ["All", *STATES]:
                        m = groups[k]
                        row = dict(
                            group=k,
                            target_day=weekday,
                            lead_day=d + 1,
                            sites=m.sum(),
                            blocks=(y[:, m, 0].sum(1) > 0).sum(),
                            forecasts=int(y[:, m, 0].sum()),
                        )
                        row.update(record("crps_pct", v[m].mean(), boot[:, m].mean(1)))
                        if row["blocks"] < 8:
                            row.update(crps_pct_lo95=np.nan, crps_pct_hi95=np.nan)
                        weekdays.append(row)
            old = pd.read_csv(OUT / "fig5c_calendar.csv").query('service=="all"')
            new = pd.DataFrame(weekdays).query('group=="All" and lead_day==1')
            np.testing.assert_allclose(old.crps_pct, new.crps_pct, atol=2e-6)
    return {"fig4_direction": output, "fig4_same_targets": match, "fig4_weekdays": weekdays}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issues", action="store_true")
    args = parser.parse_args()
    a = load("main")
    s, m, checks, cv = groups(a)
    counts = next(expected_counts(a, [0]))
    assert counts.sum() == 9584082 and B == 3999
    ids = (a["anchors"] - a["anchors"][0]) // (14 * 48)
    assert 1 + ids.max() == 29
    w = np.random.default_rng(20261221).exponential(size=(B, 29))
    tables = benchmark(a, s, m, checks, cv, w, counts)
    if args.issues:
        tables.update(issue_checks(a, s, m, checks, w, counts))
    for file, rows in tables.items():
        tab = pd.DataFrame(rows)
        tab["refresh_hours"] = 24
        tab["test_start"] = "2025-04-01"
        tab["test_end"] = "2026-05-08"
        publish(tab, OUT / (file + ".csv"))
        print(file, len(tab), flush=True)


if __name__ == "__main__":
    main()
