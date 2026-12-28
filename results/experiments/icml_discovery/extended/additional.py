"""Chronological weekly load forecasts on public data outside the five fev panels."""

# ruff: noqa: E402
import hashlib
import os
import sys
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RUN_CACHE", str(HERE))  # required at import only, no caches written
sys.path.insert(0, str(HERE.parent / "preserved"))
import repair

# isort: split
import chronos_control as cc
from prior import gather, np, pd, ranks, torch

EXTERNAL = HERE.parents[3] / "code/data/external"
ESDF = EXTERNAL / "esdf"
EXCLUDE = {"Belgium", "Germany", "Hungary", "Netherlands"}
CONTEXT, ERRORS, FIT = 4, 28, 52
START = CONTEXT + ERRORS + FIT
METRICS = repair.KEYS + tuple(k.replace("_2h", "_14h") for k in repair.NAMES) + ("variogram",)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def neso():
    """Settlement periods count elapsed half-hours from local midnight."""
    records, hashes = [], []
    for year in range(2019, 2027):
        f = EXTERNAL / "neso" / f"historic_demand_{year}.csv"
        d = pd.read_csv(f)
        hashes.append(dict(file=f.name, sha256=digest(f)))
        if "FORECAST_ACTUAL_INDICATOR" in d:
            assert d.FORECAST_ACTUAL_INDICATOR.eq("A").all()
        fmt = {2023: "%d-%b-%y", 2025: "%Y-%m-%d", 2026: "%Y-%m-%d"}.get(year, "%d-%b-%Y")
        local = pd.to_datetime(d.SETTLEMENT_DATE, format=fmt)
        assert local.dt.year.eq(year).all()
        periods = d.SETTLEMENT_PERIOD
        assert np.array_equal(periods, d.groupby("SETTLEMENT_DATE").cumcount() + 1)
        utc = local.dt.tz_localize("Europe/London").dt.tz_convert("UTC") + pd.to_timedelta(
            (periods - 1) * 30, unit="min"
        )
        # Independent check of DST handling with a UTC -> local date round trip.
        np.testing.assert_array_equal(
            utc.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize(), local
        )
        records.append(pd.Series(d.ND.to_numpy(float), index=utc))
    half = pd.concat(records)
    expected = pd.date_range("2019-01-01", "2026-08-18 22:30", tz="UTC", freq="30min")
    assert expected.equals(half.index) and (half > 0).all()
    counts = half.groupby(half.index.tz_convert("Europe/London").normalize()).size().value_counts()
    assert counts[46] == 8 and counts[50] == 7 and counts.index.isin([46, 48, 50]).all()
    hourly = half.resample("h").mean()
    assert np.array_equal(hourly, half.to_numpy().reshape(-1, 2).mean(1))
    return {"Great Britain": hourly}, hashes


def europe():
    """Keep the supplied regular hour labels. Their timezone is unspecified."""
    assert (ESDF / "COMMIT.txt").read_text().split()[
        0
    ] == "0036608424c12597a4dbebf564842593831d0b54"
    rows, hashes = {}, []
    for f in sorted((ESDF / "Data/reformed_data_updated/real_Europe_data_reformed").glob("*.xlsx")):
        if f.stem in EXCLUDE:
            continue
        d = pd.read_excel(f, usecols=["Data_Hour", "Load"])
        ts = pd.to_datetime(d.Data_Hour, format="%Y/%m/%d/%H")
        assert pd.date_range("2014-12-31 23:00", "2019-04-30 23:00", freq="h").equals(
            pd.DatetimeIndex(ts)
        )
        # Trailing blanks indicate different series endpoints, no interpolation.
        n = int(d.Load.notna().sum())
        assert (d.Load.iloc[:n] > 0).all() and d.Load.iloc[n:].isna().all()
        rows[f.stem] = pd.Series(d.Load.iloc[:n].to_numpy(float), index=ts.iloc[:n])
        hashes.append(dict(file=f.name, sha256=digest(f)))
    assert len(rows) == 14
    return rows, hashes


def panels(task, p, *, with_levels=False, training_only=False):
    source, hashes = {"neso": neso, "europe": europe}[task]()
    manifest = HERE / f"{task}_sources.csv"
    if manifest.exists():
        pd.testing.assert_frame_equal(pd.DataFrame(hashes), pd.read_csv(manifest))
    else:
        pd.DataFrame(hashes).to_csv(manifest, index=False)
    y = []
    times = []
    j = []
    week = []
    audit = []
    for i, (name, series) in enumerate(source.items()):
        ts = series.index
        take = np.flatnonzero((ts.dayofweek == 0) & (ts.hour == 0))
        assert np.all(np.diff(take) == 168)
        take = take[take + 168 <= len(series)]
        n = len(take)
        assert n > START and np.all(
            np.diff(ts.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(1, "h")
        )
        sl = take[:, None] + np.arange(168)
        y.append(series.to_numpy()[sl])
        times.extend(ts[take])
        j.extend([i] * n)
        week.extend(np.arange(n))
        audit.append(
            dict(
                task=task,
                series=name,
                clock="UTC" if task == "neso" else "as supplied",
                data_start=ts[0],
                data_end=ts[-1],
                start_context=ts[take[0]],
                start_errors=ts[take[CONTEXT]],
                fit_start=ts[take[START - FIT]],
                fit_end=ts[take[START] - 1],
                fit_weeks=FIT,
                test_start=ts[take[START]],
                test_end=ts[take[-1] + 167],
                test_weeks=n - START,
                leading_hours=int(take[0]),
                trailing_hours=int(len(ts) - take[-1] - 168),
            )
        )
    ys = np.concatenate(y)
    assert np.isfinite(ys).all() and (ys > 0).all()
    dates = pd.DatetimeIndex(times)
    j = np.asarray(j)
    week = np.asarray(week)
    inputs = np.flatnonzero(week >= CONTEXT)
    if training_only:
        inputs = inputs[week[inputs] < START]
    past = inputs[:, None] + np.arange(-CONTEXT, 0)
    assert np.all(j[inputs, None] == j[past]) and np.all(week[past] < week[inputs, None])
    assert np.all(dates[inputs] - dates[past[:, -1]] == timedelta(days=7))
    context = ys[past].reshape(len(inputs), 672)
    norm = context.mean(1)
    print(
        task,
        "weekly origins",
        len(inputs),
        "fit",
        len(source) * FIT,
        "test",
        0 if training_only else sum(a["test_weeks"] for a in audit),
        flush=True,
    )
    torch.set_num_threads(4)
    forecasts = []
    for i in range(0, len(inputs), 64):
        batch = context[i : i + 64]
        v = cc.predict(p, batch)
        if i == 0:
            drift = np.max(np.abs(v[:1] - cc.predict(p, batch[:1]))) / norm[0]
            assert drift < 1.0e-4
        forecasts.append(v)
        if i % 1024 == 0:
            print(task, "forecasts", i + len(v), flush=True)
    torch.set_num_threads(1)
    q = np.concatenate(forecasts)
    assert (q >= 0).all() and np.all(np.diff(q, axis=-1) >= 0)
    error = (ys[inputs] - np.median(q, axis=-1)) / np.maximum(
        q[:, :, 24] - q[:, :, 3], 0.01 * norm[:, None]
    )
    result = []
    for train in (True, False):
        w = week[inputs]
        idx = np.flatnonzero((w >= START - FIT) & (w < START) if train else w >= START)
        donors = idx[:, None] + np.arange(-ERRORS, 0)
        rows = inputs[idx]
        assert np.all(j[inputs[donors]] == j[rows, None])
        assert np.all(inputs[donors] == rows[:, None] + np.arange(-ERRORS, 0))
        assert np.all(dates[rows] - dates[inputs[donors[:, -1]]] == timedelta(days=7))
        z = ys[rows] / norm[idx, None]
        margins = q[idx].transpose(0, 2, 1) / norm[idx, None, None]
        h = gather(margins, ranks(error[donors]))
        np.testing.assert_array_equal(np.sort(h, axis=1), margins)
        day = (week[rows] - START) * 7
        meta = pd.DataFrame(
            dict(
                j=j[rows],
                cluster=j[rows],
                day=day,
                b=day // 14,
                week=dates[rows].dayofweek,
                date=dates[rows],
            )
        )
        assert meta.week.eq(0).all()
        if with_levels:
            result.append((meta, h, ys[inputs[donors]] / norm[idx, None, None], z))
        else:
            result.append((meta, h, z))
        if training_only:
            assert meta.day.max() == -7 and meta.day.nunique() == FIT
            return result[0]
    assert result[0][0].date.max() + timedelta(days=7) == result[1][0].date.min()
    if not with_levels:
        pd.DataFrame(audit).assign(batch_drift=drift).to_csv(HERE / f"{task}_dates.csv", index=False)
    return result


def compare(task, tr, te, c):
    """Static components of preserved.repair.fit, including the original seeds and checks."""
    Q, _, _ = repair.build(tr, c, True)
    R, _, (move, lock) = repair.build(te, c, False)
    m, m1 = repair.mass(tr[0]), repair.mass(te[0])
    A = np.einsum("i,ihjk->hjk", m, Q)
    scale = A[:, 0, 0]
    assert np.all(scale > 0)
    G = Q / scale[None, :, None, None]

    def choose(a):
        return repair.solve(np.einsum("i,ijk->jk", m, a))

    weights = {
        "history": np.eye(len(repair.KEY))[0],
        "direct": choose(G[:, 2]),
        "fixed": choose(G[:, 1:].mean(1)),
    }
    for ix, key in enumerate(repair.KEY[1:]):
        weights[key] = np.eye(len(repair.KEY))[ix + 1]
    labels = {"fixed": "joint_fit", "direct": "ramp_fit"}
    scores = {}
    logs = []
    for name, w in weights.items():
        assert w.min() >= 0 and abs(w.sum() - 1.0) < 1.0e-10
        val = np.einsum("j,ihjk,k->ih", w, R, w)
        np.testing.assert_allclose(val[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
        val[:, 0] = R[:, 0, 0, 0]
        scores[name] = {metric: 100 * val[:, k] for k, metric in enumerate(METRICS)}
        scores[name]["scaled_mean"] = (val[:, :3] / scale[None, :]).mean(1)
        logs.append(
            dict(
                task=task,
                source="chronos",
                power=c,
                method=labels.get(name, name),
                protected=m1 @ lock,
                changed=m1 @ (move * w).sum(1),
                **dict(zip(repair.KEY, w, strict=True)),
            )
        )
    frames = []
    windows = [("full", 0), ("last260", 260), ("last40", 40)] if task == "neso" else [("full", 0)]
    for period, weeks in windows:
        meta = te[0].iloc[-weeks:].copy()
        assert len(meta) == weeks or weeks == 0
        meta["b"] = (meta.day - meta.day.min()) // 14
        s = {
            k: {metric: a[-weeks:] for metric, a in values.items()} for k, values in scores.items()
        }
        tab = repair.comparisons(task, meta, s, 14).replace({"method": labels, "ref": labels})
        assert tab[tab.metric == "peak"]["diff"].eq(0.0).all()
        tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
        tab["power"] = c
        tab["source"] = "chronos"
        tab["period"] = period
        tab["first_hour"] = str(meta.date.min())
        tab["last_hour"] = str(meta.date.max() + timedelta(hours=167))
        tab["weeks"] = meta.date.nunique()
        frames.append(tab)
        print(
            task,
            period,
            c,
            tab.query(
                'ref=="history" and metric in ("ramp","total","scaled_mean","energy","rms_ramp") and method in ("ramp_fit","joint_fit")'
            )
            .pivot(index="method", columns="metric", values="skill")
            .round(3)
            .to_string(),
            flush=True,
        )
    return pd.concat(frames, ignore_index=True), pd.DataFrame(logs)


def run():
    repair.configure()
    p = cc.pipeline()
    for task in sys.argv[1:] or ("neso", "europe"):
        tr, te = panels(task, p)
        parts = []
        for c in repair.CAPS:
            parts.append(compare(task, tr, te, c))
            for ix, key in enumerate(("scores", "weights")):
                pd.concat([r[ix] for r in parts], ignore_index=True).to_csv(
                    HERE / f"{task}_chronos_{key}.csv", index=False
                )


if __name__ == "__main__":
    run()
