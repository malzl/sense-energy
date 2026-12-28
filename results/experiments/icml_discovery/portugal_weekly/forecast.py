"""Chronological Monday forecasts for the Portuguese UCI panel. Offline CPU only."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
for library in ("OPENBLAS", "OMP", "NUMEXPR", "NUMBA", "MKL"):
    os.environ[library + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ["RUN_CACHE"])
sys.path.insert(0, str(HERE.parent / "neural_load"))
sys.path.insert(0, str(HERE.parent / "online"))

# isort: split
from chronos_control import GRID, REV, gather, np, pd, pipeline, predict, ranks, torch  # noqa: E402
from extra_portugal import PUBLIC, source  # noqa: E402

SPLITS = {"original": ("fit", "test"), "additional": ("test",)}


def read(cohort):
    if cohort == "original":
        with np.load(PUBLIC / "electricity.npz", allow_pickle=False) as data:
            y = data["y"]
            dates = pd.DatetimeIndex(data["dates"])
            ids = data["ids"]
            meta = json.loads((PUBLIC / "electricity.json").read_text())
            assert ids.tolist() == meta["ids"] and len(ids) == 64
            assert hashlib.sha256(y.astype("<f8").tobytes()).hexdigest() == meta["y_sha256"]
    else:
        dates, y, ids = source()
        assert len(ids) == 259
    # Mean kW over each pair of half-hours. Missing clock-change days
    # remain missing in the targets and are filled only in the input.
    assert (dates == pd.date_range("2012-01-01", "2014-12-31")).all()
    y = y.reshape(len(dates), len(ids), 24, 2).mean(-1).transpose(1, 0, 2).copy()
    assert np.nanmin(y) >= 0.0
    missing = ~np.isfinite(y)
    assert np.array_equal(missing, np.broadcast_to(missing[:1, :, :1], y.shape))
    assert missing[0, :, 0].sum() == 6
    return dates, y


def origins(dates, y, cohort):
    starts = np.arange(28, len(dates) - 6)
    starts = starts[dates[starts].dayofweek == 0]
    complete = np.isfinite(y[0]).all(1)
    good = np.stack([complete[starts + i] for i in range(7)]).all(0)
    dates_ok = starts[good]
    # Carry forward the final observation before each excluded date.
    filled = y.copy()
    for i in np.flatnonzero(~complete):
        assert i > 0 and np.isfinite(y[:, i - 1]).all()
        filled[:, i] = y[:, i - 1, -1, None]
    assert np.isfinite(filled).all()
    np.testing.assert_array_equal(filled[:, complete], y[:, complete])
    context = dates_ok[:, None] + np.arange(-28, 0)
    upper = dates_ok[:, None] + np.arange(7)
    assert (context[:, -1] + 1 == dates_ok).all() and (upper[:, 0] == dates_ok).all()
    values = filled[:, context].reshape(len(y), len(context), 672)
    truth = y[:, upper].reshape(len(y), len(context), 168)
    assert np.isfinite(truth).all()
    means = values.mean(-1)
    data = {}
    for part in SPLITS[cohort]:
        year = 2013 if part == "fit" else 2014
        selected = (dates[dates_ok].year == year) & (dates[dates_ok + 6].year == year)
        eligible = dates[starts].year == year
        eligible &= dates[starts + 6].year == year
        assert np.all(dates[dates_ok[selected]].dayofweek == 0)
        cases = []
        donors = []
        counts = []
        zero = short = 0
        for j in range(len(y)):
            for k in np.flatnonzero(selected):
                if means[j, k] <= 0.0:
                    zero += 1
                    continue
                prev = np.flatnonzero((dates_ok + 7 <= dates_ok[k]) & (means[j] > 0.0))[-28:]
                if len(prev) < 20:
                    short += 1
                    continue
                pick = prev[np.floor(GRID * len(prev)).astype(int)]
                assert len(np.unique(pick)) == len(prev)
                offset = j * len(context)
                cases.append(offset + k)
                donors.append(offset + pick)
                counts.append(len(prev))
        cases = np.array(cases)
        donors = np.stack(donors)
        j = cases // len(context)
        day = dates_ok[cases % len(context)]
        origin_donors = dates_ok[donors % len(context)]
        assert (donors // len(context) == j[:, None]).all()
        assert np.all(origin_donors + 7 <= day[:, None])
        assert len(cases) + zero + short == selected.sum() * len(y)
        first = dates_ok[selected].min()
        meta = pd.DataFrame(
            dict(j=j, cluster=j, day=day, week=dates[day].dayofweek, b=(day - first) // 14)
        )
        audit = dict(
            cohort=cohort,
            split=part,
            source_series=len(y),
            series=meta.j.nunique(),
            weeks_in_year=int(eligible.sum()),
            weeks_without_clock_change=int(selected.sum()),
            excluded_clock=int((eligible.sum() - selected.sum()) * len(y)),
            excluded_zero_context=zero,
            excluded_history=short,
            cases=len(meta),
            first=dates[day.min()].date(),
            last=dates[day.max() + 6].date(),
            dates=meta.day.nunique(),
            blocks=meta.b.nunique(),
            min_donors=min(counts),
            max_donors=max(counts),
            cases_below_28=sum(n < 28 for n in counts),
            latest_error_gap_days=int((day[:, None] - origin_donors - 6).min()),
            inputs_with_fill=int((~complete[context[cases % len(context)]]).any(1).sum()),
            min_context_mean=means.ravel()[cases].min(),
            slots=168,
            context=672,
        )
        print(audit, flush=True)
        data[part] = (cases, donors, meta, audit)
    return data, values.reshape(-1, 672), truth.reshape(-1, 168)


def run(model, cohort):
    start = time.monotonic()
    dates, y = read(cohort)
    groups, x, actual = origins(dates, y, cohort)
    active = np.unique(
        np.concatenate(
            [arr.ravel() for cases, donor, _, _ in groups.values() for arr in (cases, donor)]
        )
    )
    lookup = np.full(len(x), -1, dtype=int)
    lookup[active] = np.arange(len(active))
    h = x[active]
    mean = h.mean(1)
    assert np.min(mean) > 0.0
    truth = actual[active]
    del x, actual
    # The cache contains only temporary inputs and forecasts, outside this directory.
    forecasts = np.empty((len(h), 168, 28), float)
    print(cohort, len(h), "contexts", flush=True)
    for i in range(0, len(h), 64):
        v = predict(model, h[i : i + 64])
        if i == 0:
            standalone = predict(model, h[:1])
            delta = np.max(np.abs(v[:1] - standalone)) / mean[0]
            assert delta < 1.0e-4
        forecasts[i : i + 64] = v
        if i % 1024 == 0:
            print(cohort, i + len(v), "elapsed", round(time.monotonic() - start, 1), flush=True)
    assert np.isfinite(forecasts).all() and np.min(forecasts) >= 0.0
    err = (truth - np.median(forecasts, axis=-1)) / np.maximum(
        forecasts[:, :, 24] - forecasts[:, :, 3], 0.01 * mean[:, None]
    )
    audits = []
    for part, (cases, donors, meta, audit) in groups.items():
        obs = lookup[cases]
        past = lookup[donors]
        assert min(obs.min(), past.min()) >= 0
        scale = mean[obs]
        margins = forecasts[obs].transpose(0, 2, 1) / scale[:, None, None]
        paths = gather(margins, ranks(err[past]))
        np.testing.assert_array_equal(np.sort(paths, axis=1), margins)
        targets = truth[obs] / scale[:, None]
        np.testing.assert_allclose(targets * scale[:, None], truth[obs], atol=1.0e-10)
        assert np.isfinite(paths).all() and np.isfinite(targets).all()
        temporary = CACHE / f"{cohort}_{part}_working.npz"
        np.savez(temporary, h=paths, y=targets, **{k: meta[k].to_numpy() for k in meta.columns})
        temporary.replace(CACHE / f"{cohort}_{part}.npz")
        audit.update(first_batch_relative_difference=delta, checkpoint=REV, contexts=len(h))
        audits.append(audit)
        del paths, margins
    pd.DataFrame(audits).to_csv(HERE / f"{cohort}_chronology.csv", index=False, mode="x")
    print(cohort, "forecast complete", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    model = pipeline()
    assert next(model.model.parameters()).device.type == "cpu"
    for cohort in sys.argv[1:] or list(SPLITS):
        assert cohort in SPLITS
        run(model, cohort)
