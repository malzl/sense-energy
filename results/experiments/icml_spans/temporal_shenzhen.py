"""Repeat the original Shenzhen preprocessing sensitivity, outside model selection.

Set FEV_CACHE to a directory containing the published Parquet file and the
earlier sz_speed.csv checked by shenzhen.py. Both must already be present.
Use --verify-only to audit the sources without fitting. The full command fits
the original fixed models in an isolated temporary directory and creates new
aggregate CSVs. No previous model output is used to make predictions.
"""

import argparse
import os
import tempfile
from pathlib import Path

os.environ.update(
    SPANS_SLOTS="96",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)

import fev_peaks
import numpy as np
import pandas as pd
import pyarrow as pa
import shenzhen
import torch

ROOT = Path(__file__).resolve().parent
TASK = "SZ_TAXI_15T"
DOMAINS = ("fev_" + TASK, "shenzhen_source")
VERSIONS = ("published", "source")
SEEDS = (413, 103, 1709)
METRICS = ("duration", "gap", "nine", "four")
METHODS = ("history", "alt", "hist_mix", "nested", "nested_mix", "value", "value_mix", "hindsight")


def sources():
    cache = Path(os.environ.get("FEV_CACHE", ".cache/fev-peaks"))
    for name in (fev_peaks.MANIFEST["tasks"][TASK]["file"], "sz_speed.csv"):
        if not (cache / name).is_file():
            raise FileNotFoundError(cache / name)
    # The source readers verify both SHA-256 digests, the published test
    # targets, the full road identifiers at single precision and the timeline.
    published = fev_peaks.read(TASK)
    source = shenzhen.check()
    assert published[1:] == source[1:] and published[2] == 10
    for (_, dates), (_, dates2) in zip(published[0], source[0], strict=True):
        np.testing.assert_array_equal(dates, dates2)

    x, y = [np.stack([d.ravel() for d, _ in items]) for items, _, _ in (source, published)]
    zeros = x == 0
    assert x.shape == y.shape == (156, 2976)
    assert (x >= 0).all() and (y[zeros] > 0).all()
    np.testing.assert_array_equal(x[~zeros], y[~zeros])
    starts = np.arange(x.shape[1] - published[2] * 96, x.shape[1], 96)
    road, win = np.nonzero(zeros[:, starts - 1])
    i = starts[win]
    # Vectorised check independent of the per-road loop in shenzhen.py.
    # Require the point to the right of the origin to be inside the test window.
    index = np.arange(x.shape[1])[None, :]
    previous = np.where((index < i[:, None]) & ~zeros[road], index, -1).max(1)
    following = np.where((index >= i[:, None]) & ~zeros[road], index, x.shape[1]).min(1)
    assert (previous >= 0).all()
    ok = following < i + 96
    j, origin, left, right = road[ok], i[ok], previous[ok], following[ok]
    interpolated = (x[j, left] * (right - origin + 1) + x[j, right] * (origin - 1 - left)) / (
        right - left
    )
    matches = np.isclose(interpolated, y[j, origin - 1], rtol=1e-5, atol=1e-6)
    counts = dict(
        roads=len(x),
        periods=x.shape[1],
        windows=len(starts),
        cases=len(x) * len(starts),
        source_nonzero=int((~zeros).sum()),
        source_zero=int(zeros.sum()),
        unchanged_nonzero=int(((x == y) & ~zeros).sum()),
        replaced_zero=int(((y > 0) & zeros).sum()),
        last_zero=len(road),
        first_positive_in_window=int(ok.sum()),
        consistent_with_interpolation=int(matches.sum()),
        unmatched_with_positive=int((~matches).sum()),
        no_positive_in_window=int((~ok).sum()),
    )
    assert (counts["source_nonzero"], counts["source_zero"]) == (349307, 114949)
    assert (counts["cases"], counts["last_zero"], counts["consistent_with_interpolation"]) == (
        1560,
        397,
        388,
    )
    print(counts, flush=True)
    return (published, source), counts


def verify_arrays(domain, local):
    """Check every regenerated predictor, label and test trajectory against archived data if present."""
    old = ROOT / "local" / domain
    for part, n in [("train", 2496), ("test", 1560)]:
        path = local / domain / part
        frame = pd.read_csv(path / "index.csv")
        assert len(frame) == n and frame.j.nunique() == 156
        assert not frame.duplicated(["j", "day"]).any()
        if not (old / part / "index.csv").is_file():
            continue
        pd.testing.assert_frame_equal(frame, pd.read_csv(old / part / "index.csv"))
        for f in path.glob("*.npy"):
            before = np.load(old / part / f.name, mmap_mode="r")
            np.testing.assert_array_equal(before, np.load(f, mmap_mode="r"))
        print(domain, part, "all regenerated arrays match original inputs", flush=True)


def fit_version(domain, inputs, temporary):
    # All imports of LOCAL and OUT must refer to the temporary directory.
    import data
    import fit
    import score
    import timing_policy

    assert data.LOCAL == fit.LOCAL == score.LOCAL == temporary / "local"
    assert data.OUT == score.OUT == temporary / "summaries"
    assert timing_policy.OUT == data.OUT
    assert tuple(score.SEEDS) == SEEDS and score.K == (8, 16, 24)
    assert not (data.LOCAL / domain).exists()
    for train in (True, False):
        data.prepare(domain, fev_peaks.panel(*inputs, train), train)
    verify_arrays(domain, data.LOCAL)
    score.history(domain, refresh=True)
    timing_policy.run(domain)
    target = domain + "_timing.csv"
    timing = pd.read_csv(data.OUT / target)
    previous_timing = ROOT / "summaries" / target
    if previous_timing.exists():
        pd.testing.assert_frame_equal(timing, pd.read_csv(previous_timing), atol=1e-8, rtol=0)
    for seed in SEEDS:
        for model in ("nested", "value"):
            assert not fit.model_file(domain, model, seed, 100).exists()
            fit.fit(domain, model, seed)
    results = score.evaluate(domain, methods=("nested", "value"))
    meta = pd.read_csv(data.LOCAL / domain / "test/index.csv")
    tag = f"{domain}_{domain}_100_413-103-1709"
    seeds = pd.read_csv(data.OUT / f"{tag}_seeds.csv")
    assert set(seeds.method) == {"nested", "nested_mix", "value", "value_mix"}
    assert len(seeds) == 12 and not seeds.duplicated(["method", "seed"]).any()
    assert set(seeds.seed) == set(SEEDS)
    seeds = seeds[["method", "seed", *METRICS]].copy()
    archived = ROOT / "summaries" / f"{tag}.csv"
    old = None
    if archived.exists():
        old = pd.read_csv(archived)
        old = old[old.ref == "history"].set_index(["method", "metric"])
    # Model fits may vary with thread count. Non-learned scores must replicate.
    for model in METHODS:
        for metric in METRICS:
            if metric not in results[model]:
                continue
            avg = pd.Series(results[model][metric]).groupby(meta.j).mean().mean()
            if model in ("history", "alt", "hist_mix", "hindsight"):
                if old is not None:
                    np.testing.assert_allclose(
                        avg, old.loc[(model, metric), "mean"], rtol=0, atol=1e-8
                    )
            else:
                np.testing.assert_allclose(
                    avg, seeds.loc[seeds.method == model, metric].mean(), rtol=0, atol=1e-6
                )
    return meta, results, seeds, old, timing


def paired(meta, left, right, method, ref, version):
    """Same paired exponential weights as the fixed design; also try five-day blocks."""
    from score import summarize

    common = [m for m in METRICS if m in left and m in right]
    both = {
        "contrast": {m: left[m].astype(float) for m in common},
        "history": {m: right[m].astype(float) for m in common},
    }
    rows = []
    for width in (14, 5):
        d = summarize(meta.assign(b=meta.day // width), both)
        d = d[d.method == "contrast"].copy()
        d["method"], d["ref"], d["version"], d["block_days"] = method, ref, version, width
        d["ref_mean"] = d["mean"] - d["diff"]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main(inputs, counts):
    names = ("preprocessing", "seeds", "results", "changes", "timing")
    destinations = [ROOT / "summaries" / f"selected_shenzhen_{name}.csv" for name in names]
    for dest in destinations:
        if dest.exists():
            raise FileExistsError(dest)
    import data

    with tempfile.TemporaryDirectory(prefix="shenzhen-fixed-") as work:
        temporary = Path(work)
        # Bind output locations before importing the training and scoring modules.
        data.LOCAL = temporary / "local"
        data.OUT = temporary / "summaries"
        data.LOCAL.mkdir()
        data.OUT.mkdir()
        completed = [
            fit_version(d, args, temporary) for d, args in zip(DOMAINS, inputs, strict=True)
        ]
        pd.testing.assert_frame_equal(completed[0][0], completed[1][0])
        train_frames = [pd.read_csv(data.LOCAL / d / "train/index.csv") for d in DOMAINS]
        pd.testing.assert_frame_equal(*train_frames)
    rows, seedrows, changes, timings = [], [], [], []
    for (meta, results, seeds, old, timing), version in zip(completed, VERSIONS, strict=True):
        seedrows.append(seeds.assign(version=version))
        timings.append(timing.assign(version=version, block_days=14))
        pairs = [(m, "history") for m in METHODS] + [
            ("nested_mix", m) for m in ("value_mix", "alt")
        ]
        for method, ref in pairs:
            z = paired(meta, results[method], results[ref], method, ref, version)
            z["archived_mean"] = (
                [old.loc[(method, m), "mean"] for m in z.metric] if old is not None else np.nan
            )
            z["change_from_archive"] = z["mean"] - z.archived_mean
            rows.append(z)
    table = pd.concat(rows, ignore_index=True)
    for method in METHODS:
        changes.append(
            paired(
                completed[0][0],
                completed[1][1][method],
                completed[0][1][method],
                method,
                method,
                "source_minus_published",
            )
        )
    for ref in ("history", "value_mix", "alt"):
        # Compare the advantage over a common reference, allowing the input,
        # target and scale to differ between the two data versions.
        deltas = []
        for _, r, _, _, _ in completed:
            deltas.append({m: r["nested_mix"][m] - r[ref][m] for m in METRICS if m in r[ref]})
        name = "nested_mix_minus_" + ref
        changes.append(
            paired(completed[0][0], deltas[1], deltas[0], name, name, "source_minus_published")
        )
    frames = [
        pd.DataFrame([counts]),
        pd.concat(seedrows, ignore_index=True),
        table,
        pd.concat(changes, ignore_index=True),
        pd.concat(timings, ignore_index=True),
    ]
    for dest, frame in zip(destinations, frames, strict=True):
        frame.to_csv(dest, index=False, mode="x")
    print(
        table.query('block_days==14 and metric=="nine" and ref=="history"')[
            ["version", "method", "mean", "diff", "archived_mean", "change_from_archive"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    versions, summary = sources()
    if not options.verify_only:
        main(versions, summary)
