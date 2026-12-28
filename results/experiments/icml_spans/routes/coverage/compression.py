"""Exact breakpoint representation for five-minute and half-hourly decisions.

Without arguments, run all 1,180 native five-minute Redset origins.
With --paths, run the three paired PathFM samples and the full clinical
panel. Compare the direct empirical mean over 28 paths to reconstruction
from the triples at every window up to six hours and every 1% capacity
increment through 20% of the historical mean.
Only aggregate results are written. No source observations, IDs or paths.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import extra
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "approximation"))
from demo import encode_day  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, help="Local archive for the half-hourly analyses")
    args = parser.parse_args()
    half_hourly = args.paths is not None
else:
    half_hourly = False

T = 48 if half_hourly else 288
H, B, D = T // 4, 20, 0.20
GRID = np.arange(1, B + 1) / 100
START, END = np.nonzero(np.triu(np.tri(T, k=H - 1)))
WIDTH = END - START + 1
N = len(START)
TRIPLE = np.dtype([("left", "<u2"), ("right", "<u2"), ("upper", "<f8")], align=False)
assert N == T * H - H * (H - 1) // 2 == (510 if half_hourly else 18180)
assert TRIPLE.itemsize == 12 and GRID[-1] == D


def direct(paths):
    """Literal capped reduction using the maximum outside each candidate window."""
    before = np.maximum.accumulate(np.pad(paths, ((0, 0), (1, 0))), axis=1)
    after = np.maximum.accumulate(np.pad(paths[:, ::-1], ((0, 0), (1, 0))), axis=1)[:, ::-1]
    gap = paths.max(axis=1, keepdims=True) - np.maximum(before[:, START], after[:, END + 1])
    out = np.empty((B, N))
    buf = np.empty_like(gap)
    for i, d in enumerate(GRID):
        np.minimum(gap, d, out=buf)
        out[i] = buf.mean(axis=0)
    return out, np.minimum(gap, D)


def reconstruct(paths, expected):
    """Decode by adding the amount carried by each span to every covering window."""
    # The first copy of each unique row is enough. Its integer multiplicity
    # retains the exact empirical weight. Do not merge paths between cases.
    _, idx, inverse, counts = np.unique(
        paths, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    np.testing.assert_array_equal(paths[idx][inverse], paths)
    mass = np.zeros((H, T, B))
    count_by_path = []
    error = 0.0
    for pos, mult in zip(idx, counts, strict=True):
        encoded = encode_day(paths[pos] / D, h=H, d_max=1.0)
        # Round-trip through the stated packed payload before reconstruction.
        atoms = np.frombuffer(np.asarray(encoded, dtype=TRIPLE).tobytes(), dtype=TRIPLE)
        count_by_path.append(len(atoms))
        lower = 0.0
        individual = np.zeros((H, T))
        for atom in atoms:
            left, right = int(atom["left"]), int(atom["right"])
            upper = D * atom["upper"]
            assert 0 <= left <= right < T and right - left + 1 <= H and lower < upper <= D
            # For each possible start, the span first fits at duration
            # right-start+1. Prefix summation then includes longer windows.
            starts = np.arange(max(0, right - H + 1), left + 1)
            individual[right - starts, starts] += upper - lower
            mass[right - starts, starts] += mult * np.clip(GRID - lower, 0, upper - lower)
            lower = upper
        gap = individual.cumsum(axis=0)[WIDTH - 1, START]
        error = max(error, float(np.max(np.abs(expected[pos] - gap))))
    decoded = mass.cumsum(axis=0)[WIDTH - 1, START].T / len(paths)
    lengths = np.asarray(count_by_path)
    assert counts.sum() == len(paths) and counts.max() <= 255 and lengths.max() <= H
    return decoded, lengths, counts, error


def evaluate(frame, paths):
    n, m, t = paths.shape
    assert (n, m, t) == (len(frame), 28, T)
    assert np.isfinite(paths).all() and (paths >= 0).all()
    aggregate = []
    gaps = absolute = relative = 0.0
    for i, case in enumerate(paths):
        true, gap = direct(case)
        fitted, lengths, counts, err = reconstruct(case, gap)
        residual = np.abs(true - fitted)
        gaps = max(gaps, err)
        absolute = max(absolute, float(residual.max()))
        relative = max(relative, float((residual / GRID[:, None]).max()))
        aggregate.append(
            (
                len(counts),
                int(lengths @ counts),
                int(lengths.sum()),
                int((lengths == 0) @ counts),
                int((lengths == 0).sum()),
                int(lengths.max()),
            )
        )
        if (i + 1) % (2000 if half_hourly else 200) == 0:
            print("Checked", i + 1, "origins", flush=True)
    assert max(gaps, absolute, relative) < 1e-12
    a = np.array(aggregate, dtype=int)
    rows = []
    for unique in (False, True):
        num_paths = a[:, 0] if unique else np.full(n, m)
        lengths = a[:, 2] if unique else a[:, 1]
        # With duplicates collapsed, both encodings store one byte per
        # multiplicity and one byte per origin for the number of unique paths.
        metadata = 1 + num_paths if unique else np.zeros(n, dtype=int)
        raw = num_paths * T * 8 + metadata
        dense = n * B * N * 8
        packed = lengths * TRIPLE.itemsize + num_paths + metadata
        rows.append(
            dict(
                deduplicate=unique,
                origins=n,
                series=frame.j.nunique(),
                T=T,
                H=H,
                B=B,
                D=D,
                windows=N,
                levels_evaluated=n * N * B,
                path_window_levels=n * m * N * B,
                stored_profiles=num_paths.sum(),
                empty_chains=a[:, 4 if unique else 3].sum(),
                max_length=a[:, 5].max(),
                triples=lengths.sum(),
                max_triples_per_origin=lengths.max(),
                mean_triples_per_origin=lengths.mean(),
                mean_triples_per_path=lengths.sum() / num_paths.sum(),
                multiplicity_and_count_bytes=metadata.sum(),
                length_bytes=num_paths.sum(),
                raw_path_bytes=raw.sum(),
                triple_bytes=packed.sum(),
                dense_value_bytes=dense,
                raw_to_triples=raw.sum() / packed.sum(),
                dense_to_triples=dense / packed.sum(),
                max_gap_error=gaps,
                max_value_error=absolute,
                max_capacity_fraction_error=relative,
            )
        )
    return pd.DataFrame(rows)


def archived(root):
    os.environ["SPANS_SLOTS"] = "48"
    sys.path.insert(0, str(HERE.parents[1]))
    from budget_paths import path_inputs
    from data import LOCAL, load

    out = []
    for domain, n in (("nhs", 1540), ("electricity", 1280), ("redset", 1866), ("nhs", 21240)):
        frame = pd.read_csv(LOCAL / domain / "test/index.csv")
        if n == 21240:
            paths = load(domain, "test", "daily")
            method = "chronos3_error_ranks"
        else:
            ix, forecasts = path_inputs(domain, root)
            frame = frame.iloc[ix].reset_index(drop=True)
            paths = forecasts["pathfm"]
            method = "pathfm"
        assert paths.shape == (n, 28, 48)
        counts = evaluate(frame, paths)
        counts.insert(0, "panel", domain)
        counts.insert(1, "method", method)
        # A half-hour endpoint fits in one byte. Keep the two-byte
        # comparison as the primary estimate for a common record layout.
        counts["triple_bytes_uint8_endpoints"] = counts.triple_bytes - 2 * counts.triples
        counts["raw_bytes_float32"] = (
            counts.raw_path_bytes - counts.multiplicity_and_count_bytes
        ) // 2 + counts.multiplicity_and_count_bytes
        out.append(counts)
        print(counts.to_csv(index=False), flush=True)
    pd.concat(out, ignore_index=True).to_csv(HERE / "compression_forecasts.csv", index=False)


if __name__ == "__main__":
    if half_hourly:
        archived(args.paths)
    else:
        frame, _, paths = extra.panel("fev_redset_5T")
        assert len(frame) == 1180
        out = evaluate(frame, paths)
        out.to_csv(HERE / "compression.csv", index=False)
        print(out.to_csv(index=False))
