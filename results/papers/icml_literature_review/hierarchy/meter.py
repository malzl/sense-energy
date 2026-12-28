"""Meter-to-site checks using original v2 readings and existing marginal forecasts only.

Run from repository root with .venv/bin/python -B results/papers/icml_literature_review/hierarchy/meter.py
Only panel summaries are written. Use --dry-run to send the same results to stdout only.
The first experiment uses 64 whole historical days as 64 forecast scenarios. The second
restricts those days to the same weekday as the target. An optional third experiment uses
archived day-ahead Chronos-3 Large marginal forecasts on exact clock-matched days, ordering
the draws by the recent 64 complete daily profiles. The only change within a comparison is
whether the meters are paired on the same historical day or permuted independently.
The recent_by_weekday comparison permutes only among matching weekdays within those same
64 days. This retains weekday composition, age and every meter's set of daily trajectories.
"""

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from build_panel import pretest_outliers  # noqa: E402
from common import ARCHIVE, DATA, OUT, PRETEST_END  # noqa: E402

N = 64
N_REPEATS = 8
SEED = 413


def input_panel():
    roster = pd.read_csv(OUT / "roster.csv").sort_values("j")
    multi = roster[roster.meters > 1].copy()
    assert multi.trust.nunique() == len(multi)
    with np.load(OUT / "panel.npz") as data:
        parent = data["y"]
        wall = pd.DatetimeIndex(data["wall"])
        changes = data["clock_change"][::48]
    ind = pd.read_parquet(DATA / "processed/elec/meter/series_index.parquet")
    members = ind[ind.site_code.isin(multi.site)]
    wide = pd.read_parquet(
        DATA / "processed/elec/meter/wide_raw.parquet", columns=members.series_id.to_list()
    )
    assert wide.index.tz_localize(None).equals(wall)
    pretest = wall.normalize() <= pd.Timestamp(PRETEST_END)
    active = pd.Series(
        wide.loc[pretest, members.series_id].notna().mean().to_numpy() >= 0.10, index=members.index
    )
    active |= ~active.groupby(members.site_code).transform("any") & members.n_observed.gt(0)
    members = members[active].sort_values(["site_code", "series_id"]).reset_index(drop=True)
    # No duplicate pair survives within this subset under the v2 construction.
    np.testing.assert_array_equal(
        members.groupby("site_code").size().reindex(multi.site), multi.meters
    )
    ids = members.series_id.to_list()
    t = (
        ds.dataset(DATA / "interim/consumption_halfhourly.parquet")
        .to_table(
            columns=["mpxn", "datetime", "consumption_kwh", "is_estimated", "is_interpolated"],
            filter=ds.field("mpxn").isin(ids) & (ds.field("energy_type") == "elec"),
        )
        .to_pandas()
    )
    r = wide.index.get_indexer(t.datetime)
    cols = pd.Index(ids).get_indexer(t.mpxn)
    assert (r >= 0).all() and (cols >= 0).all()
    raw = np.full((len(wide), len(ids)), np.nan)
    raw[r, cols] = t.consumption_kwh.to_numpy()
    bad = np.zeros_like(raw, bool)
    bad[r, cols] = (t.is_estimated | t.is_interpolated).to_numpy()
    clean = np.where(bad | pretest_outliers(raw, pretest), np.nan, raw)
    assert np.nanmin(clean) >= 0
    days = wall[::48]
    assert (days == days.normalize()).all()
    panels = {}
    for site in multi.itertuples():
        x = clean[:, members.index[members.site_code == site.site]].copy()
        np.testing.assert_array_equal(x.sum(axis=1).astype("float32"), parent[:, site.j])
        panels[site.j] = x.reshape(-1, 48, x.shape[1])
    cases = pd.read_parquet(OUT / "cases/d01.parquet")
    cases = cases[
        cases.j.isin(multi.j)
        & cases.split.eq("test")
        & cases.eligible
        & ~cases.clock_change
        & cases.observed.eq(48)
    ].copy()
    assert ((cases["first"] - cases["last"]) == 16).all()
    np.testing.assert_array_equal(days[cases["first"] // 48], cases.day)
    return multi, members, panels, days, changes, cases


def load_marginal(cases, members):
    """Align legacy raw-grid forecast start and issue with v2 wall-clock timestamps."""
    root = ARCHIVE / "chronos3/large/hierarchy"
    with np.load(root / "native/meter_quantiles_d01.npz") as f:
        keys, forecast, levels = f["keys"], f["quantiles"], f["levels"]
    old = (
        pd.read_parquet(ARCHIVE / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    )
    cold = old.iloc[keys[:, 0]].copy().reset_index(drop=True)
    cold["meter"] = keys[:, 1]
    cold["row"] = np.arange(len(cold))
    # Reconstruct the old fixed roster to verify within-site meter order.
    oldsites = pd.read_csv(ARCHIVE / "roster.csv")
    oldsites = oldsites[oldsites.groupby("organisation_name").site.transform("size") >= 2]
    ind = pd.read_parquet(DATA / "processed/elec/meter/series_index.parquet")
    ind = ind[ind.site_code.isin(oldsites.site)]
    active = ind.coverage_in_grid.ge(0.1)
    active |= ~active.groupby(ind.site_code).transform("any") & ind.n_observed.gt(0)
    ind = ind[active].sort_values(["site_code", "series_id"]).reset_index(drop=True)
    np.testing.assert_array_equal(ind.site_code.to_numpy()[keys[:, 1]], cold.site)
    cold["series"] = ind.series_id.to_numpy()[keys[:, 1]]
    clock = pd.DatetimeIndex(np.load(ARCHIVE / "panel.npz")["utc"])
    # An archived forecast for 23:00 to 22:30 on the stored grid cannot be treated
    # as a forecast of the midnight-to-midnight day. Match both boundaries.
    cold["issue"] = cold.issue.dt.tz_localize(None)
    selected = cold[
        (clock[cold["first"]] == cold.day)
        & (clock[cold["last"]] + timedelta(minutes=30) == cold.issue)
    ]
    valid = cases[["site", "j", "day", "issue"]].merge(
        selected[["site", "day", "issue", "row", "series"]], on=["site", "day", "issue"]
    )
    lookup = {}
    prob = (0.5 + np.arange(N)) / N
    p = np.clip(np.searchsorted(levels, prob) - 1, 0, len(levels) - 2)
    a = (prob - levels[p]) / (levels[p + 1] - levels[p])
    assert np.all((a >= 0) & (a <= 1))
    for (j, day), g in valid.groupby(["j", "day"]):
        wanted = members.series_id[members.site_code == g.site.iloc[0]]
        order = g.set_index("series").loc[wanted, "row"].to_numpy()
        assert len(order) == len(g)
        q = forecast[order].transpose(2, 1, 0)
        assert np.isfinite(q).all() and q.shape == (len(levels), 48, len(order))
        lookup[(j, day)] = (1 - a[:, None, None]) * q[p] + a[:, None, None] * q[p + 1]
    return lookup


def metrics(x, scale):
    """Inputs (sample, half-hour, meter). Intensity units in points of training mean."""
    total = x.sum(axis=-1)
    k = total.argmax(axis=1)
    peak = total.max(axis=1)
    peaks = x.max(axis=1).sum(axis=1)
    gap = peaks - peak
    assert (gap >= -1e-10).all() and (peak > 0).all()
    ramp = np.abs(np.diff(total, axis=1))
    contrib = 100 * x[np.arange(len(x)), k] / peak[:, None]
    np.testing.assert_allclose(contrib.sum(1), 100)
    z = np.column_stack(
        [
            peak * 100 / scale,
            k,
            (total >= 0.9 * peak[:, None]).sum(1),
            ramp.max(axis=1) * 100 / scale,
            ramp.argmax(axis=1) + 1,
            gap * 100 / scale,
            100 * gap / peaks,
            contrib,
        ]
    )
    return z


LABELS = [
    "peak",
    "peak_time",
    "near_peak_count",
    "ramp",
    "ramp_end_time",
    "gap",
    "relative_gap",
    "contribution_share",
]


def crps(x, y):
    # Column-wise empirical CRPS followed by the mean across component shares.
    w = (2 * np.arange(N) + 1 - N) / (N * N)
    z = np.abs(x - y).mean(0) - w @ np.sort(x, axis=0)
    return np.r_[z[:7], z[7:].mean()]


def pair_scores(x, y, scale, rng, weekdays=None):
    shared = crps(metrics(x, scale), y)
    if weekdays is not None:
        groups = [np.flatnonzero(weekdays == wd) for wd in np.unique(weekdays)]
    repeats = []
    for _ in range(N_REPEATS):
        r = x.copy()
        for m in range(1, r.shape[2]):
            if weekdays is None:
                r[:, :, m] = x[rng.permutation(N), :, m]
            else:
                for g in groups:
                    r[g, :, m] = x[rng.permutation(g), :, m]
        repeats.append(crps(metrics(r, scale), y))
    return np.stack([shared, np.mean(repeats, 0)])


def replay():
    multi, members, panels, days, changes, cases = input_panel()
    cached = load_marginal(cases, members)
    obs_records = []
    pred = []
    units = multi.set_index("j")
    usable = {j: np.isfinite(x).all((1, 2)) & ~changes for j, x in panels.items()}
    for row in cases.sort_values(["j", "day"]).itertuples():
        ix = row.first // 48
        series = panels[row.j]
        scale = units.loc[row.j, "scale_kwh"]
        assert usable[row.j][ix]
        actual = series[ix]
        y = metrics(actual[None], scale)[0]
        highs = actual.max(axis=0)
        near = actual >= 0.9 * highs
        peak_at = actual.sum(axis=1).argmax()
        record = dict(j=row.j, day=row.day, weekday=row.day.dayofweek < 5)
        obs_records.append(
            dict(
                **record,
                relative_gap=y[6],
                gap=y[5],
                peak=y[0],
                meters=series.shape[2],
                dominant_share=y[7:].max(),
                same_slot=int(len(np.unique(actual.argmax(0))) == 1),
                simultaneous_maxima=int((actual == highs).all(axis=1).any()),
                simultaneous_near_maxima=int(near.all(axis=1).any()),
                near_maxima_at_site_peak=int(near[peak_at].all()),
            )
        )
        past = np.flatnonzero(usable[row.j] & (48 * np.arange(len(days)) + 47 <= row.last))
        groups = {"recent": past, "weekday": past[days[past].dayofweek == row.day.dayofweek]}
        for mode, idx in groups.items():
            if len(idx) < N:
                continue
            ix_all = idx[-N:]
            assert (ix_all * 48 + 47 <= row.last).all() and not changes[ix_all].any()
            x = series[ix_all]
            templates = {mode: x}
            if mode == "recent":
                templates["recent_by_weekday"] = x
            seed = SEED + int(row.j) * 100000 + ix
            if mode == "recent" and (row.j, row.day) in cached:
                tie = np.random.default_rng(seed + 10000000).random(x.shape)
                ranks = np.lexsort((tie, x), axis=0).argsort(axis=0)
                templates["archived_marginal"] = np.take_along_axis(
                    cached[row.j, row.day], ranks, axis=0
                )
            for label, tmpl in templates.items():
                weekdays = (
                    days[ix_all].dayofweek.to_numpy() if label == "recent_by_weekday" else None
                )
                scores = pair_scores(tmpl, y, scale, np.random.default_rng(seed), weekdays)
                pred.append(dict(**record, method=label, shared=scores[0], independent=scores[1]))
    return pd.DataFrame(obs_records), pd.DataFrame(pred)


def sections(frame):
    yield "all", frame
    yield "Monday-Friday", frame[frame.weekday]
    yield "Saturday-Sunday", frame[~frame.weekday]


def summarize_obs(observed):
    for group, f in sections(observed):
        proportions = [
            "same_slot",
            "simultaneous_maxima",
            "simultaneous_near_maxima",
            "near_maxima_at_site_peak",
        ]
        for variable in ["peak", "gap", "relative_gap", "dominant_share", *proportions]:
            value = f.groupby("j")[variable].mean()
            yield dict(
                method="observed",
                subset=group,
                sites=f.j.nunique(),
                dates=f.day.nunique(),
                cases=len(f),
                metric=variable,
                observed=value.mean() * (100 if variable in proportions else 1),
            )


def summarize_scores(f, method, group):
    # Common calendar multipliers account for common weather, holidays and serial dependence.
    # Bootstrap trust multipliers are also applied. Each site belongs to a different trust.
    f = f.reset_index(drop=True)
    broad = np.stack([np.stack(f.shared), np.stack(f.independent)], axis=1)
    nboot = 3999
    rng = np.random.default_rng(SEED)
    fortnight = ((f.day - f.day.min()).dt.days // 14).to_numpy()
    days = rng.exponential(size=(nboot, fortnight.max() + 1))
    by_site = []
    draws = np.zeros((nboot, 2, len(LABELS)))
    w_sum = np.zeros(nboot)
    for indices in f.groupby("j").indices.values():
        idx = np.asarray(indices)
        w = days[:, fortnight[idx]]
        by_site.append(broad[idx].mean(0))
        site_weight = rng.exponential(size=nboot)
        w = w / w.sum(1, keepdims=True) * site_weight[:, None]
        draws += (w @ broad[idx].reshape(len(idx), -1)).reshape(draws.shape)
        w_sum += site_weight
    draws /= w_sum[:, None, None]
    by_site = np.stack(by_site, axis=0)
    shared, independent = by_site.mean(0)
    ds, di = draws[:, 0], draws[:, 1]
    left_out = (by_site.sum(0, keepdims=True) - by_site) / (len(by_site) - 1)
    leave_out_gain = 100 * (left_out[:, 0] / left_out[:, 1] - 1)
    lo, hi = np.percentile(100 * (ds / di - 1), [2.5, 97.5], axis=0)
    for k, target in enumerate(LABELS):
        yield dict(
            method=method,
            subset=group,
            sites=f.j.nunique(),
            dates=f.day.nunique(),
            cases=len(f),
            metric=target,
            shared=shared[k],
            independent=independent[k],
            relative_pct=100 * (shared[k] / independent[k] - 1),
            lo=lo[k],
            hi=hi[k],
            sites_better=(by_site[:, 0, k] < by_site[:, 1, k]).sum(),
            omit_one_min=leave_out_gain[:, k].min(),
            omit_one_max=leave_out_gain[:, k].max(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    obs, pred = replay()
    rows = list(summarize_obs(obs))
    for method, df in pred.groupby("method"):
        for group, g in sections(df):
            if method == "archived_marginal" and group != "all":
                continue
            rows.extend(summarize_scores(g, method, group))
    results = pd.DataFrame(rows)
    print(results.query("subset == 'all'").round(4).to_string(index=False))
    if not args.dry_run:
        results.to_csv(Path(__file__).with_name("meter.csv"), index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
