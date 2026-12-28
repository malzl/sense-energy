"""Rebuild inputs, trajectories and labels and test the time boundaries of the ICML panels.

Run in the project root after preparing the input panels. Pass --include-nhs only
in the authorised environment. --public-cache points to the prepare_public.py cache
and allows independent replication of the two public half-hourly source files.
The clinical check starts at original site totals, using the frozen forecasts.
No private rows, model states or predictions are written.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from validation_history import TASKS

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent / "icml_public"
ALL = TASKS + ("fev_SZ_TAXI_15T", "shenzhen_source")
DAY = pd.Timedelta("24h")


def verify_weather():
    """Check all issue times, causal imputations and archived external forecasts."""
    # The private preprocessor also defines a module named score.
    original_path = sys.path.copy()
    import nhs_source  # noqa: F401

    # isort: split
    import build_panel
    import common
    import weather

    panel, roster = common.load_panel()
    y = panel["y"]
    assert not (y == 0).any()
    assert np.all(np.diff(panel["wall"]) == 1800 * 10**9)
    np.testing.assert_array_equal(panel["utc"], common.true_utc(panel["wall"]))
    np.testing.assert_array_equal(panel["hist"], build_panel.causal_fill(y))
    days = pd.DatetimeIndex(panel["day"])
    np.testing.assert_array_equal(panel["clock_change"], days.isin(common.CLOCK_CHANGES))
    np.testing.assert_array_equal(panel["holiday"], days.isin(common.bank_holidays()))
    ref = days.to_series().between("2023-06-01", "2025-03-30").to_numpy()
    np.testing.assert_array_equal(
        np.nanmean(np.where(ref[:, None], y, np.nan), axis=0), roster.scale_kwh.astype("float32")
    )
    counts = np.vstack([np.zeros((1, y.shape[1]), int), np.cumsum(np.isfinite(y), axis=0)])
    start, cube, _, past, short = weather.past_series(panel, roster)
    assert short == 0
    totals = {}
    for case in ("confirm", "test"):
        df = weather.case_frame(case, 1)
        first, last, j = (df[k].to_numpy() for k in ("first", "last", "j"))
        assert ((df.day - df.issue) == pd.Timedelta("7h30min")).all()
        assert (first == last + 16).all() and (days[first] == df.day).all()
        assert (counts[last + 1, j] - counts[last - 335, j] >= 269).all()
        assert (counts[last + 1, j] > counts[last - 47, j]).all()
        assert (counts[first + 48, j] - counts[first, j] == df.observed).all()
        f = weather.issued_future(start, cube, panel, past, df, 1)
        assert f["complete"].all()
        with np.load(common.OUT / "inputs" / f"temperature_{case}_d01.npz") as saved:
            np.testing.assert_array_equal(saved["past"], past.astype("float32"))
            np.testing.assert_array_equal(saved["future"], f["future"].astype("float32"))
            np.testing.assert_array_equal(saved["j"], j)
            np.testing.assert_array_equal(saved["day"], df.day.to_numpy())
        totals[case] = len(df)
    sys.path[:] = original_path
    del sys.modules["score"]
    return int(np.isnan(y).sum()), sum(totals.values())


def verify_public(name, cache):
    ref = json.loads((PUBLIC / (name + ".json")).read_text())
    if cache is not None:
        sys.path.insert(0, str(PUBLIC))
        import prepare_public

        with TemporaryDirectory() as tmp:
            getattr(prepare_public, name)(cache, Path(tmp))
            check = json.loads((Path(tmp) / (name + ".json")).read_text())
            assert check["source_sha256"] == ref["source_sha256"]
            with (
                np.load(Path(tmp) / (name + ".npz")) as reloaded,
                np.load(PUBLIC / (name + ".npz")) as saved,
            ):
                for key in ("dates", "y", "groups", "ids"):
                    np.testing.assert_array_equal(reloaded[key], saved[key])
    with np.load(PUBLIC / (name + ".npz")) as src:
        values = src["y"]
        assert hashlib.sha256(values.astype("<f8").tobytes()).hexdigest() == ref["y_sha256"]
        dates = pd.DatetimeIndex(src["dates"]).as_unit("ns")
    assert dates[0] == pd.Timestamp(ref["first"]) and dates[-1] == pd.Timestamp(ref["last"])
    return values, dates


def original_rows(name, train, inputs, m, obs, old, q):
    """Check target dates, scales and complete history values independently of saved features."""
    j = int(m.j.iloc[0])
    assert m.j.eq(j).all()
    if name == "nhs":
        import nhs_source as clinical

        start = pd.Timestamp(2024 if train else 2025, 6, 1)
        dates = clinical.date
        y = clinical.y[:, j]
        target = dates.get_indexer(start + pd.to_timedelta(m.day, unit="D"))
        ref = clinical.valid[:, j] & (dates < start)
        scale = np.full(len(m), y[ref].mean())
        f = inputs[(inputs.j == j) & ~inputs.clock_change & inputs.observed.eq(48)]
        valid = f.d.sort_values().to_numpy()
    elif name in ("redset", "electricity"):
        data, dates = inputs
        y = data[:, j]
        target = m.day.to_numpy()
        valid = np.flatnonzero((np.isfinite(y) & (y >= 0)).all(axis=1))
        start = 30 if name == "redset" else dates.get_loc("2013-01-01")
        scale = np.full(len(m), y[valid[valid <= start - 2]].mean())
    else:
        items, first, w = inputs
        y, dates = items[j]
        days = (dates - first).days
        target = days.get_indexer(m.day)
        valid = np.flatnonzero((np.isfinite(y) & (y >= 0)).all(1))
        if train:
            assert (dates[target] + DAY <= first).all()
        else:
            assert np.array_equal(target, np.arange(len(y) - w, len(y)))
        scale = None
    assert (target >= 0).all() and np.isin(target, valid).all()
    assert (dates[target].dayofweek == m.week).all()
    lag = 2 if name in ("nhs", "redset", "electricity") else 1
    end = np.searchsorted(valid, target - lag, side="right")
    n = np.minimum(end, 28)
    assert n.min() >= (28 if lag == 2 else 5)
    recent = valid[
        end[:, None] - n[:, None] + np.floor((np.arange(28) + 0.5) * n[:, None] / 28).astype(int)
    ]
    assert np.all(dates[recent[:, -1]] <= dates[target] - lag * DAY)
    if scale is None:
        scale = np.array([y[valid[r - k : r]].mean() for k, r in zip(n, end, strict=True)])
    assert np.isfinite(scale).all() and (scale > 0).all()
    np.testing.assert_array_equal(y[target] / scale[:, None], obs)
    np.testing.assert_array_equal(y[recent] / scale[:, None, None], old)
    assert np.isfinite(q).all() and (np.diff(q, axis=2) >= -1e-8).all()
    return dates[target].as_unit("ns")


def compare(name, part, gen, inputs):
    from features import features
    from peak_spans import STEP, H, T, gap, recover, soft_targets
    from score import path_summary

    base = ROOT / "local" / name
    data = base / part
    train = part == "train"
    meta = pd.read_csv(data / "index.csv")
    assert not meta.duplicated(["j", "day"]).any()
    fields = ("x", "y", "label", "daily", "alt")
    arrays = {
        f: np.load(data / (f + ".npy"), mmap_mode="r")
        for f in fields
        if (data / (f + ".npy")).exists()
    }
    assert {"x", "y", "label"}.issubset(arrays)
    if not train:
        assert set(arrays) == set(fields)
    rows = []
    pos = 0
    largest = 0.0
    for m, obs, old, daily, alt, q in gen:
        end = pos + len(m)
        pd.testing.assert_frame_equal(
            m.reset_index(drop=True),
            meta.iloc[pos:end].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
        dates = original_rows(name, train, inputs, m, obs, old, q)
        rows.extend(dates)
        expected = dict(
            x=features(q, old, daily, m), y=obs, label=soft_targets(obs), daily=daily, alt=alt
        )
        for k, arr in arrays.items():
            np.testing.assert_array_equal(arr[pos:end], expected[k])
        # Every duration up to six hours. Check the identity independently of soft_targets.
        for k in range(1, H + 1):
            values = np.minimum(
                gap(obs, k)[:, None, :] / (STEP * np.arange(1, 5)[None, :, None]), 1
            )
            err = np.abs(recover(arrays["label"][pos:end], k) - values)
            largest = max(largest, float(err.max()))
            assert (err < 2e-6).all()
        pos = end
    assert pos == len(meta) and all(len(z) == pos for z in arrays.values())
    if not train:
        for field, file in [("daily", "ranks"), ("alt", "other")]:
            with np.load(base / (file + ".npz")) as z:
                ranks = {k: z[k] for k in z.files}
            for start in range(0, pos, 256):
                ix = slice(start, start + 256)
                dur, by_k = path_summary(arrays[field][ix])
                np.testing.assert_array_equal(ranks["dur"][ix], dur)
                for k, z in by_k.items():
                    np.testing.assert_array_equal(ranks["s" + str(k)][ix], z)
    return (
        meta,
        pd.DatetimeIndex(rows),
        dict(
            domain=name,
            phase=part,
            cases=pos,
            series=meta.j.nunique(),
            slots=T,
            hours=24,
            start_first=min(rows),
            start_last=max(rows),
            day_groups=meta.day.nunique(),
            exact_rows=pos,
            matched_daily_alt=pos if "daily" in arrays else 0,
            verified_values=pos * 4 * (T * H - H * (H - 1) // 2),
            max_absolute_error=largest,
            checked_cached_histories=0 if train else 2 * pos,
        ),
    )


def audit(name, cache):
    start_time = time.monotonic()
    os.environ["SPANS_SLOTS"] = str(
        np.load(ROOT / "local" / name / "train/y.npy", mmap_mode="r").shape[1]
    )
    imputed, weather_cases = 0, 0
    if name == "nhs":
        imputed, weather_cases = verify_weather()
        import nhs_source
        from data import clinical

        inputs = [nhs_source.setup(flag)[0] for flag in (True, False)]
        gen = [clinical(flag) for flag in (True, False)]
    elif name in ("redset", "electricity"):
        from public import panel

        inputs = [verify_public(name, cache)] * 2
        gen = [panel(name, flag) for flag in (True, False)]
    else:
        import fev_peaks
        import shenzhen

        inputs = [
            shenzhen.check()
            if name == "shenzhen_source"
            else fev_peaks.read(name.removeprefix("fev_"))
        ] * 2
        gen = [fev_peaks.panel(*inputs[0], flag) for flag in (True, False)]
    train, dates, fit_row = compare(name, "train", gen[0], inputs[0])
    _, tests, test_row = compare(name, "test", gen[1], inputs[1])
    assert dates.max() + DAY <= tests.min()
    ahead = pd.Timedelta(
        "7h30min" if name == "nhs" else "24h" if name in ("electricity", "redset") else "0h"
    )
    issue = tests.min() - ahead
    boundary = int((tests - ahead < dates.max() + DAY).sum())
    fit_row.update(input_meter_slots_filled=imputed, weather_cases=weather_cases)
    test_row.update(first_issue=issue, earlier_refit_too_late=boundary)
    if name in TASKS:
        import temporal_selection as model

        meta, fit, valid = model.split(name)
        pd.testing.assert_frame_equal(meta, train)
        accepted = model.fit_indices(name, meta)
        assert np.array_equal(accepted, np.flatnonzero(dates + DAY <= issue))
        assert np.isin(fit, accepted).all() and np.isin(valid, accepted).all()
        assert dates[fit].max() + DAY <= dates[valid].min() - ahead
        assert dates[valid].max() + DAY <= issue
        fit_row.update(
            fit_rows=len(fit),
            last_fit_start=dates[fit].max(),
            validation_rows=len(valid),
            first_validation_start=dates[valid].min(),
            last_validation_start=dates[valid].max(),
            refit_rows=len(accepted),
            omitted_before_test=len(train) - len(accepted),
            refit_last_start=dates[accepted].max(),
            refit_too_late=0,
        )
    elapsed = round(time.monotonic() - start_time, 2)
    print(
        "VALIDATED",
        json.dumps([dict(**r, elapsed_seconds=elapsed) for r in (fit_row, test_row)], default=str),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-cache", type=Path)
    parser.add_argument("--include-nhs", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--single", choices=ALL, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=ROOT / "summaries/validated_panels.csv")
    args = parser.parse_args()
    if args.single:
        audit(args.single, args.public_cache)
        return

    def execute(name):
        cmd = [sys.executable, "-Bu", __file__, "--single", name]
        if args.public_cache is not None:
            cmd += ["--public-cache", str(args.public_cache)]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        rows = json.loads(out.stdout.split("VALIDATED ")[-1])
        print(name, rows[0]["cases"], rows[1]["cases"], rows[0]["elapsed_seconds"], flush=True)
        return rows

    tasks = ALL if args.include_nhs else ALL[1:]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        output = [row for result in pool.map(execute, tasks) for row in result]
    table = pd.DataFrame(output)
    table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
