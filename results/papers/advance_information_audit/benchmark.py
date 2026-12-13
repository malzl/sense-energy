"""Recheck the v2 benchmark from saved forecasts without writing to source archives.

Run .venv/bin/python -B results/papers/advance_information_audit/benchmark.py.
Only aggregate audit tables are written beside this script. Anonymised site indices
are used internally. No inference or retraining of the large models is required.
"""

import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = ROOT / "results/experiments/hospital_forecast_v2"
P = ROOT / "results/papers/advance_information_ncomms/figures/fig2_scores"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
import references as refs  # noqa: E402  # only to rebuild the two fitted reference forecasts in memory

LEADS = (1, 2, 7, 14)
BIG = "large_c32768_none"
REFIT = "lgb_long_refit"
TAU = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])


def wis(y, q):
    # Equivalent central-interval representation of WIS, independent of score.py.
    val = 0.5 * abs(y - q[..., 6])
    for k in (0, 1, 3):
        lo, hi = q[..., k], q[..., -1 - k]
        val += TAU[k] * (hi - lo) + np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return val / 3.5


def crps(y, q):
    # Integrate squared CDF errors in observation space, including endpoint atoms.
    val = np.maximum(q[..., 0] - y, 0) + np.maximum(y - q[..., -1], 0)
    for k, v in enumerate(np.diff(TAU)):
        width = q[..., k + 1] - q[..., k]
        u = TAU[k]
        t = np.clip((y - q[..., k]) / np.where(width > 0, width, 1), 0, 1)
        val += width * (u * u + u * v + v * v / 3 + (1 - 2 * u) * (1 - t) - v * (1 - t * t))
    return val


def eligible(c, counts, delay=0):
    stop = c["last"].to_numpy() + 1 - delay
    j = c.j.to_numpy()
    days = counts[stop, j]
    return (days - counts[stop - 336, j] >= 269) & (days > counts[stop - 48, j])


def screen_checks():
    """Rebuild the 77-site panel from interim meter readings using several cutoffs."""
    import pyarrow.dataset as ds
    from build_panel import pretest_outliers

    data = ROOT / "code/data"
    roster = pd.read_csv(R / "roster.csv")
    index = pd.read_parquet(data / "processed/elec/meter/series_index.parquet")
    index = index[index.site_code.isin(roster.site)].sort_values("series_id").reset_index(drop=True)
    grid = pd.date_range("2022-12-07", "2026-05-08 23:30", freq="30min", tz="UTC")
    source = ds.dataset(data / "interim/consumption_halfhourly.parquet")
    rows = source.to_table(
        columns=["mpxn", "datetime", "consumption_kwh", "is_estimated", "is_interpolated"],
        filter=ds.field("mpxn").isin(index.series_id.tolist())
        & (ds.field("energy_type") == "elec"),
    ).to_pandas()
    assert not rows.duplicated(["mpxn", "datetime"]).any()
    values = np.full((len(grid), len(index)), np.nan)
    quality = np.zeros_like(values, dtype=bool)
    i, j = grid.get_indexer(rows.datetime), pd.Index(index.series_id).get_indexer(rows.mpxn)
    assert i.min() >= 0 and j.min() >= 0
    values[i, j] = rows.consumption_kwh
    quality[i, j] = rows.is_interpolated | rows.is_estimated
    with np.load(R / "panel.npz") as f:
        target = f["y"]
    for cutoff in ("2025-05-31 23:30", "2025-05-18 16:00", "2025-03-17 23:30"):
        before = grid <= pd.Timestamp(cutoff, tz="UTC")
        observed = np.isfinite(values[before]).mean(0)
        outlier = pretest_outliers(values, before)
        clean = np.where(quality | outlier, np.nan, values)
        n_meters = n_dropped = 0
        columns = []
        for site in roster.site:
            ids = np.flatnonzero(index.site_code.eq(site))
            active = [k for k in ids if observed[k] >= 0.1] or [k for k in ids if observed[k] > 0]
            use = []
            for k in active:
                for other in use:
                    both = before & np.isfinite(values[:, k]) & np.isfinite(values[:, other])
                    if (
                        both.sum() >= 1000
                        and (values[both, k] == values[both, other]).mean() >= 0.99
                    ):
                        n_dropped += 1
                        break
                else:
                    use.append(k)
            assert use
            n_meters += len(use)
            columns.append(clean[:, use].sum(1))
        y = np.array(columns, dtype=np.float32).T
        y[y < 0] = np.nan
        changes = ~np.isclose(y, target, equal_nan=True)
        print(
            "Meter cutoff",
            cutoff,
            "members",
            n_meters,
            "dropped",
            n_dropped,
            "changed slots",
            changes.sum(),
            "in test",
            changes[grid >= "2025-06-01"].sum(),
        )
        if cutoff == "2025-05-31 23:30":
            assert not changes.any()


def panel_checks(a, roster):
    wall = pd.DatetimeIndex(pd.to_datetime(a["wall"]))
    assert wall.equals(pd.date_range("2022-12-07", "2026-05-08 23:30", freq="30min"))
    assert (a["slot"] == np.arange(len(wall)) % 48).all()
    physical = wall.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
    assert (a["utc"][physical.notna()] == physical.asi8[physical.notna()]).all()
    changes = wall[physical.isna()].normalize().unique()
    assert np.array_equal(wall.normalize().isin(changes), a["clock_change"])
    finite = np.isfinite(a["y"])
    assert np.all(a["y"][finite] > 0)
    assert np.array_equal(a["hist"][finite], a["y"][finite])
    train = (wall >= "2023-06-01") & (wall < "2025-03-31")
    scale = np.nanmean(a["y"][train].astype(float), axis=0)
    assert np.allclose(scale, roster.scale_kwh, rtol=2e-5)
    assert np.array_equal(roster.j, np.arange(len(roster)))
    print("Maximum relative rounding in saved scale", max(abs(scale / roster.scale_kwh - 1)))
    print("Original site-slots kept in history on clock dates", finite[a["clock_change"]].sum())
    counts = np.vstack([np.zeros((1, len(roster)), dtype=int), finite.cumsum(axis=0)])
    frames = {}
    common = None
    iterations = []
    for h in LEADS:
        c = pd.read_parquet(R / f"cases/d{h:02d}.parquet")
        assert not c.duplicated(["day", "j"]).any()
        assert np.array_equal(roster.site.to_numpy()[c.j], c.site)
        assert np.array_equal(c.eligible, eligible(c, counts))
        assert np.array_equal(c.observed, counts[c["first"] + 48, c.j] - counts[c["first"], c.j])
        assert np.array_equal(c.clock_change, c.day.isin(changes))
        assert np.array_equal(c.day, wall[c["first"]])
        assert np.array_equal(c.issue, wall[c["last"]] + pd.Timedelta(minutes=30))
        assert (c.issue == c.day - pd.Timedelta(days=h) + pd.Timedelta(hours=16, minutes=30)).all()
        fit = json.loads((R / f"trees_d{h:02d}.json").read_text())
        for split, after in (("train", "validation"), ("validation", "test")):
            sub = c[c.split == split]
            assert (
                (sub.day + pd.Timedelta(days=1) <= c[c.split == after].issue.min()) == sub.usable
            ).all()
            m = sub[sub.eligible & sub.usable]
            for key in ("lgb_meter", "lgb_calendar", "lgb_long"):
                assert len(m) == fit[key][split + "_cases"]
                assert m.observed.sum() == fit[key][split + "_rows"]
                if split == "train":
                    iterations.extend(v["best_iteration"] for v in fit[key]["quantiles"].values())
        for b in fit[REFIT]["blocks"]:
            issue = pd.Timestamp(b["refit_issue"])
            assert issue == pd.Timestamp(b["first_target_day"]) - pd.Timedelta(
                days=h
            ) + pd.Timedelta(hours=16, minutes=30)
            m = c[c.eligible & (c.day + pd.Timedelta(days=1) <= issue)]
            assert m.day.max() == pd.Timestamp(b["last_closed_target_day"])
            assert len(m) == b["train_cases"] and m.observed.sum() == b["train_rows"]
        test = c[c.split.eq("test")].reset_index(drop=True)
        assert len(test) == 342 * len(roster)
        frame = test[test.eligible].reset_index(drop=True)
        frames[h] = (c, frame)
        use = test.eligible & test.observed.gt(0) & ~test.clock_change
        keys = pd.MultiIndex.from_frame(test.loc[use, ["day", "j"]])
        common = keys if common is None else common.intersection(keys)
        physical_delta = test.day.dt.tz_localize("Europe/London") - test.issue.dt.tz_localize(
            "Europe/London"
        )
        n_dst = (physical_delta[use] != pd.Timedelta(hours=24 * h - 16.5)).sum()
        print("D", h, "scored", use.sum(), "slots", test.observed[use].sum(), "DST in gap", n_dst)
        if h == 1:
            delayed = eligible(test, counts, 33) & test.observed.gt(0) & ~test.clock_change
            print("Delay, lose and gain cases", sum(use & ~delayed), sum(delayed & ~use))
    print("Static tree iterations", min(iterations), max(iterations))
    return frames, common, counts


def paired(delta, slots, frame, selected, block_days=14, circular=False):
    # delta is sum of scaled losses over a case. Missing slots contribute zero.
    t = (frame.day - pd.Timestamp("2025-06-01")).dt.days.to_numpy()
    nt, ns = t.max() + 1, frame.j.max() + 1
    j = frame.j.to_numpy()
    d = np.zeros((nt, ns))
    n = np.zeros_like(d)
    d[t, j] = delta * selected
    n[t, j] = slots * selected
    site_delta = d.sum(0) / n.sum(0)
    rng = np.random.default_rng(413)
    nb = int(np.ceil(nt / block_days))
    if circular:
        # Draw overlapping blocks, wrap around at end, retain exactly nt calendar days.
        starts = rng.integers(nt, size=(3999, nb, 1))
        days = ((starts + np.arange(block_days)) % nt).reshape(3999, -1)[:, :nt]
        w = np.array([np.bincount(row, minlength=nt) for row in days])
    else:
        draw = rng.multinomial(nb, np.ones(nb) / nb, size=3999)
        w = draw[:, np.arange(nt) // block_days]
    denom = w @ n
    keep = (denom > 0).all(1)
    draw = (w[keep] @ d) / denom[keep]
    lo, hi = np.quantile(draw.mean(1), [0.025, 0.975])
    return dict(
        block_days=block_days,
        circular=circular,
        scored_days=int((n.sum(1) > 0).sum()),
        cases=int(((slots > 0) & selected).sum()),
        slots=int(n.sum()),
        change=site_delta.mean(),
        lo=lo,
        hi=hi,
        site_wins=int((site_delta < 0).sum()),
        site_upper_below_zero=int((np.quantile(draw, 0.975, axis=0) < 0).sum()),
        valid_draws=int(keep.sum()),
    )


def strict_references(a, c, frame):
    # Preserve the frozen score scale and val/test masks. Only the reference
    # fit changes. The first validation issue has to follow the last full fit day.
    val = c[c.split.eq("validation") & c.eligible & c.usable].reset_index(drop=True)
    mask = pd.to_datetime(a["day"]) >= val.issue.min().normalize()
    avail = dict(a, y=a["y"].copy())
    avail["y"][mask] = np.nan
    table = refs.climatology_table(avail)
    pv, pt = (refs.climatology(f, a, table) for f in (val, frame))
    yield "climatology", refs.intervals(val, frame, a, pv, pt)
    phi = {m: refs.sarima_phi(avail, m) for m in (48, 336)}
    scores = {m: refs.site_nmae(refs.sarima(val, a, m, phi[m]), val, a) for m in phi}
    best = min(scores, key=scores.get)
    print("Last fit date", val.issue.min().date() - pd.Timedelta(days=1), "period", best)
    pv, pt = (refs.sarima(f, a, best, phi[best]) for f in (val, frame))
    yield "sarima", refs.intervals(val, frame, a, pv, pt)


def run():
    with np.load(R / "panel.npz") as f:
        a = {k: f[k] for k in f.files}
    roster = pd.read_csv(R / "roster.csv")
    frames, common, counts = panel_checks(a, roster)
    print("Common cases", len(common))
    table = pd.read_csv(P / "summary.csv").set_index(["lead", "model"])
    pairs = pd.read_csv(P / "pairs.csv").set_index(["lead", "a", "b"])
    out, comparisons = [], []

    def check_lead(h):
        c, f = frames[h]
        ordinary = ~f.holiday.to_numpy()
        all_rows = np.ones(len(f), dtype=bool)
        shared = pd.MultiIndex.from_frame(f[["day", "j"]]).isin(common)
        t = f["first"].to_numpy()[:, None] + np.arange(48)
        j = f.j.to_numpy()
        y = a["y"][t, j[:, None]].astype(float)
        y[f.clock_change] = np.nan
        slots = np.isfinite(y).sum(1)
        scale = roster.scale_kwh.to_numpy()[j]
        forecasts = R / f"forecasts/d{h:02d}"
        losses, site_scores = {}, {}

        def by_site(total, sel=all_rows):
            return np.bincount(j, total * sel) / np.bincount(j, slots * sel)

        def record(key, raw, original=False):
            q = np.maximum(raw.astype("float64"), 0)
            assert q.shape == (*y.shape, 13) and np.isfinite(q).all()
            assert np.all(q[..., 1:] >= q[..., :-1])
            v = np.nansum(wis(y, q), axis=1) * 100 / scale
            losses[key] = v
            site_scores[key] = by_site(v)
            row = dict(
                lead=h,
                model=key,
                wis=site_scores[key].mean(),
                common_wis=by_site(v, shared).mean(),
                nonholiday_wis=by_site(v, ordinary).mean(),
                cover80=100 * ((y >= q[..., 1]) & (y <= q[..., 11])).sum() / slots.sum(),
                width80_kwh=np.nanmean(np.where(np.isfinite(y), q[..., 11] - q[..., 1], np.nan)),
                bias=by_site(np.nansum(q[..., 6] - y, axis=1) * 100 / scale).mean(),
                ae=by_site(np.nansum(abs(q[..., 6] - y), axis=1) * 100 / scale).mean(),
            )
            if h == 1:
                row["crps"] = by_site(np.nansum(crps(y, q), axis=1) * 100 / scale).mean()
            if original:
                for k in ("wis", "cover80", "width80_kwh", "bias", "ae", "crps"):
                    if k in row:
                        assert abs(row[k] - table.loc[(h, key), k]) < 1e-7, (
                            key,
                            k,
                            row[k],
                            table.loc[(h, key), k],
                        )
            out.append(row)

        names = table.loc[h].index.tolist()
        for key in names:
            record(key, np.load(forecasts / f"{key}.npy", mmap_mode="r"), True)
        wins = np.vstack([site_scores[x] for x in names]).argmin(0)
        print(
            "D",
            h,
            "best counts",
            dict(zip(*np.unique(np.array(names)[wins], return_counts=True), strict=True)),
        )
        for key in names:
            if key == BIG:
                continue
            d = losses[BIG] - losses[key]
            row = paired(d, slots, f, all_rows)
            ref = pairs.loc[(h, BIG, key)]
            for k in ("change", "lo", "hi"):
                assert abs(row[k] - ref[k]) < 1e-7
            comparisons.append(dict(lead=h, a=BIG, b=key, panel="all", **row))
        tests = [(BIG, REFIT, "common", shared), (BIG, REFIT, "ordinary", ordinary)]
        if h == 1:
            for key in ["large_c32768_flag", "large_c672_flag", "large_c8192_flag"]:
                record(key, np.load(forecasts / f"{key}.npy", mmap_mode="r"))
                tests.append((key, key.replace("_flag", "_none"), "ordinary", ordinary))
            late = eligible(f, counts, 33)
            for key in [BIG, "lgb_calendar"]:
                record(key + "_delay", np.load(R / f"forecasts/delay_d01/{key}.npy", mmap_mode="r"))
                tests.append((key + "_delay", key, "joint_delay", late))
            tests.extend(
                [
                    (BIG + "_delay", "lgb_calendar_delay", "joint_delay", late),
                    ("lgb_long", "lgb_calendar", "all", all_rows),
                    ("large_c672_none", REFIT, "all", all_rows),
                ]
            )
            flag_delta = losses["large_c32768_flag"] - losses[BIG]
            for block in (7, 14, 28):
                comparisons.append(
                    dict(
                        lead=h,
                        a="large_c32768_flag",
                        b=BIG,
                        panel="ordinary",
                        **paired(flag_delta, slots, f, ordinary, block, True),
                    )
                )
            # D1 forecast gap after 16:30 can still contain an active holiday label.
            issue_holiday = a["holiday"][f["last"].to_numpy()] > 0
            print(
                "Nonholiday cases issued on a holiday", sum(ordinary & issue_holiday & (slots > 0))
            )
            tests.append(
                ("large_c32768_flag", BIG, "neither_day_holiday", ordinary & ~issue_holiday)
            )
        for key, q in strict_references(a, c, f):
            record(key + "_embargo", q.astype(np.float32))
            tests.append((key + "_embargo", key, "all", all_rows))
        for x, z, label, sel in tests:
            comparisons.append(
                dict(lead=h, a=x, b=z, panel=label, **paired(losses[x] - losses[z], slots, f, sel))
            )
        print("Rechecked", h, flush=True)

    for h in LEADS:
        check_lead(h)
    pd.DataFrame(out).to_csv(HERE / "benchmark_scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(comparisons).to_csv(HERE / "benchmark_pairs.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    if "--screens" in sys.argv:
        screen_checks()
    else:
        run()
