"""Matched comparisons for Figures 3–6. Read only completed 16:30 test scores.

Run on the scoring host. No model fits, reforecasting, network or GPU access.
Use the same 14-day draws as paper_high_demand.py. Export aggregate scores only.
"""

import os

import numpy as np
import pandas as pd
from cadence_scores import OUT as REPORTS
from cadence_scores import SITE, path_for, window_labels
from grid import DEST, HALF, load
from paper_input_rows import with_fitted_models
from site_forecasts import expected_counts, read_method
from summarise import B, publish

OUT = DEST.parent / "figure_agent/current/data/24h"
DAYS = [f"day_{k}" for k in range(1, 8)] + ["week"]
WINDOWS = DAYS + ["day_1_weekday", "day_1_weekend", "day_1_bank_holiday"]
# Reference, added-input run, model, input tested. Keep distinct cohorts separate.
MAIN = [
    ("large", "flag", "Chronos-3 Large", "Bank holiday"),
    ("base", "baseflag", "Chronos-3 Base", "Bank holiday"),
    ("c2", "chronos2flag", "Chronos-2", "Bank holiday"),
    ("cpu_uni", "cpu_time", "LightGBM", "Half-hour, weekday and month"),
    ("cpu_time", "cpu_calendar", "LightGBM", "Holiday and proximity"),
    ("cpu_uni", "cpu_calendar", "LightGBM", "Calendar"),
    ("flag", "normal", "Chronos-3 Large", "Typical temperature"),
    ("flag", "temperature", "Chronos-3 Large", "Temperature"),
    ("normal", "temperature", "Chronos-3 Large", "Forecast replacing typical temperature"),
    ("temperature", "solar", "Chronos-3 Large", "Solar irradiance"),
    ("baseflag", "basetemperature", "Chronos-3 Base", "Temperature"),
    ("basetemperature", "basesolar", "Chronos-3 Base", "Solar irradiance"),
    ("chronos2flag", "chronos2temperature", "Chronos-2", "Temperature"),
    ("chronos2temperature", "chronos2solar", "Chronos-2", "Solar irradiance"),
    ("cpu_calendar", "cpu_control", "LightGBM", "Temperature"),
    ("cpu_calendar", "cpu_ifs", "LightGBM", "Temperature and ensemble weather summaries"),
    ("cpu_control", "cpu_solar", "LightGBM", "Solar irradiance and solar index"),
    ("cpu_control", "cpu_wind", "LightGBM", "Wind speed"),
    ("cpu_control", "cpu_precip", "LightGBM", "Rain and available snow forecasts"),
    ("cpu_control", "cpu_humidity", "LightGBM", "Relative humidity"),
    ("cpu_control", "cpu_air", "LightGBM", "Air pollutants"),
    ("cpu_control", "cpu_pollen", "LightGBM", "Grass and birch pollen"),
    ("cpu_control", "cpu_traffic", "LightGBM", "Traffic if available promptly (retrospective)"),
    ("cpu_control", "cpu_beds", "LightGBM", "Trust bed returns"),
    ("cpu_control", "cpu_joint", "LightGBM", "Air pollutants, pollen and trust bed returns"),
]
VISITS = [
    ("visit", "visits", "Chronos-3 Large", "Earlier visits"),
    ("cpu_visit", "cpu_visits", "LightGBM", "Earlier visits"),
    ("cpu_visit", "cpu_stale", "LightGBM", "Visits delayed a further week"),
]


def reduce_scores(a, key, counts):
    """Match every site, origin and target, then sum CRPS within issue blocks."""
    checked = read_method(SITE / f"{key}_1440.npz", key, a, counts, 1440)
    anchors = a["anchors"]
    ids = (anchors - anchors[0]) // (48 * 14)
    n = len(a["scale"])
    x = np.zeros((1 + ids.max(), n, len(WINDOWS), 2))
    start, end = a["split"][-2:]
    for b, g in zip(anchors, ids, strict=True):
        with np.load(path_for(key, b, 0)) as data:
            assert data["origin"].item() == b
            np.testing.assert_array_equal(a["split"], data["split"])
            loss = data["crps"].astype(float)
        idx = b + np.arange(336)
        t = idx.clip(max=end - 1)
        valid = (idx >= start) & (idx < end) & (a["clock"][t] == a["clock"][b - 1])
        assert (a["utc"][t[valid]] - a["utc"][b] == HALF * (idx[valid] - b)).all()
        mask = (np.isfinite(a["y"][t]) & a["ok"][b] & valid[:, None]).T
        np.testing.assert_array_equal(np.isfinite(loss), mask)
        stats = np.stack((mask, np.nan_to_num(loss)), axis=-1)
        x[g, :, :7] += stats.reshape(n, 7, 48, 2).sum(2)
        first = t[:48]
        daytype = np.where(a["holiday"][first], 2, (a["weekday"][first] >= 5).astype(int))
        for i in np.unique(daytype):
            x[g, :, 8 + i] += stats[:, :48][:, daytype == i].sum(1)
    x[:, :, 7] = x[:, :, :7].sum(2)
    np.testing.assert_allclose(x[:, :, 8:].sum(2), x[:, :, 0])
    np.testing.assert_array_equal(x[:, :, 7, 0].sum(0), counts.sum(1))
    v = x.sum(0)
    ref = checked.pivot(index="site_j", columns="lead_window", values="crps_pct")[DAYS]
    np.testing.assert_allclose(100 * v[:, :8, 1] / v[:, :8, 0], ref, rtol=1e-7)
    print("Verified", key, int(counts.sum()), flush=True)
    return x, checked


def interval(samples):
    if samples is None:
        return np.nan, np.nan
    return np.quantile(samples, [0.025, 0.975])


def comparisons(panel, spec, ready):
    a = load(panel)
    labels = window_labels(a, 1440)
    visits = panel == "visit"
    assert labels["test_start"] == ("2024-11-01" if visits else "2025-04-01")
    counts = next(expected_counts(a, [0]))
    assert counts.sum() == (582157 if visits else 9584082)
    groups = {"All": np.ones(len(a["scale"]), bool)}
    if not visits:
        for i, label in enumerate(["Acute", "Other inpatient", "Other clinical"]):
            groups[label] = a["service"] == i
        assert [x.sum() for x in groups.values()] == [77, 11, 26, 40]
    keys = sorted({key for row in spec for key in row[:2]})
    assert set(keys) <= ready, set(keys) - ready
    data = {key: reduce_scores(a, key, counts) for key in keys}
    x0 = data[keys[0]][0]
    weights = np.random.default_rng(20261221).exponential(size=(B, len(x0)))
    for x, _ in data.values():
        np.testing.assert_array_equal(x[..., 0], x0[..., 0])
    records = []
    for window, lead in enumerate(WINDOWS[:8] if visits else WINDOWS):
        count = x0[:, :, window, 0]
        used = count.sum(0) > 0
        den = count.sum(0)[used]
        draws = weights @ count[:, used]
        score, simulated = {}, {}
        for key, (x, _) in data.items():
            numer = x[:, used, window, 1]
            score[key] = 100 * numer.sum(0) / den
            simulated[key] = 100 * (weights @ numer) / draws
        for group, members in groups.items():
            sel = members[used]
            blocks = (count[:, members].sum(1) > 0).sum()
            for base, key, method, added in spec:
                v0, v1 = score[base][sel], score[key][sel]
                if blocks >= 8:
                    r0 = simulated[base][:, sel].mean(1)
                    r1 = simulated[key][:, sel].mean(1)
                    delta = r1 - r0
                else:
                    r0 = r1 = delta = None
                row = dict(
                    panel=panel,
                    model=method,
                    reference=base,
                    run=key,
                    change=added,
                    lead_window=lead,
                    service=group,
                    sites=int(sel.sum()),
                    forecasts=int(den[sel].sum()),
                    blocks=blocks,
                    refresh_hours=24,
                    test_start=labels["test_start"],
                    test_end=labels["test_end"],
                    levels=int(data[key][1].levels.iloc[0]),
                    sites_improved=int((v1 < v0).sum()),
                    sites_tied=int((v1 == v0).sum()),
                    reference_crps_pct=v0.mean(),
                    crps_pct=v1.mean(),
                    difference_pp=(v1 - v0).mean(),
                )
                for metric, sample in [("reference_crps", r0), ("crps", r1), ("difference", delta)]:
                    row[metric + "_lo95"], row[metric + "_hi95"] = interval(sample)
                if lead in DAYS:
                    for prefix, arm in [("reference_", base), ("", key)]:
                        frame = data[arm][1]
                        s = frame[
                            frame.lead_window.eq(lead) & frame.site_j.isin(np.flatnonzero(members))
                        ]
                        for name in ("mae_pct", "coverage80_pct", "width80_pct"):
                            row[prefix + name] = s[name].mean()
                records.append(row)
    return records


def main():
    os.umask(0o077)
    progress = pd.read_csv(DEST / "fresh_progress.csv")
    ready = set(progress.query("hours==24 and period=='test' and report_ready==True").method)
    # This additional model is evaluated independently of the original queue.
    joint = pd.read_csv(REPORTS / "cpu_joint_1440.progress.csv").iloc[0]
    assert joint.model == "cpu_joint" and joint.period == "test" and joint.complete
    assert joint.issues == joint.planned_issues == 399 and joint.refresh_minutes == 1440
    ready.add(joint.model)
    rows = comparisons("main", MAIN, ready) + comparisons("visit", VISITS, ready)
    table = pd.DataFrame(rows)
    baseline = pd.read_csv(OUT / "benchmark_by_service.csv")
    check = table[table.lead_window.isin(DAYS)].merge(
        baseline,
        left_on=["reference", "service", "lead_window"],
        right_on=["method", "service", "lead_window"],
        suffixes=("", "_old"),
        validate="many_to_one",
    )
    assert check.reference.nunique() == 4 and len(check) == 5 * 4 * len(DAYS)
    for name in ("crps_pct", "crps_lo95", "crps_hi95", "mae_pct", "coverage80_pct", "width80_pct"):
        np.testing.assert_allclose(check["reference_" + name], check[name + "_old"], rtol=1e-6)
    publish(table, OUT / "input_comparisons.csv")
    publish(with_fitted_models(table, 3), DEST.parent / "revision/supplementary_data_3.csv")
    print("Checked Table 1, subgroup means and intervals. Exported", len(table), "aggregate rows.")


if __name__ == "__main__":
    main()
