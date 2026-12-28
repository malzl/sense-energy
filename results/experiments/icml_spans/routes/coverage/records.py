"""Alternative exact encodings using sparse differences from the forecast peak."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from extra import panel

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ["SPANS_SLOTS"] = "48"
from budget_paths import path_inputs  # noqa: E402
from data import load  # noqa: E402


def compare(name, method, paths, reference):
    n, m, t = paths.shape
    h = t // 4
    bit_bytes = (t + 7) // 8
    stats = np.zeros(4, dtype=np.int64)
    stride = 64
    for start in range(0, n, stride):
        x = paths[start : start + stride].reshape(-1, t)
        g = x.max(1, keepdims=True) - x

        def envelopes(a, ceiling):
            left = np.minimum.accumulate(np.minimum(a, ceiling), axis=1)
            right = np.minimum.accumulate(np.minimum(a, ceiling)[:, ::-1], axis=1)[:, ::-1]
            return np.column_stack((ceiling, left)), np.column_stack((right, ceiling))

        D = np.full((len(x), 1), 0.2)
        left, right = envelopes(g, D)
        q = np.minimum(left[:, : t - h + 1], right[:, h:]).max(1, keepdims=True)
        peak_band = g < D
        record = (g < left[:, :-1]) | (g < right[:, 1:])
        keep = record & (g < q)
        assert np.all(keep.any(axis=1) == (q.ravel() > 0))
        masks = np.packbits(keep, axis=1)
        coords = np.nonzero(keep)
        # One zero gap per nonempty mask is redundant. A strictly negative
        # entry stores the positive ceiling in its place.
        encoded = g.copy()
        encoded[np.arange(len(x)), g.argmin(1)] = -q[:, 0]
        values = encoded[coords]
        assert masks.nbytes == bit_bytes * len(x) and values.nbytes == 8 * keep.sum()
        present = np.unpackbits(masks, axis=1, count=t).astype(bool)
        raw = np.full_like(g, np.inf)
        raw[present] = values
        cap = np.maximum(0, -raw.min(axis=1, keepdims=True))
        restored = np.maximum(0, raw)
        # Equality of envelopes after capping suffices simultaneously for
        # all windows. Every shorter window can extend to an H-slot window.
        np.testing.assert_array_equal(cap, q)
        for mask in [peak_band, record]:
            a, b = envelopes(np.where(mask, g, np.inf), D)
            np.testing.assert_array_equal(a, left)
            np.testing.assert_array_equal(b, right)
        a, b = envelopes(restored, cap)
        np.testing.assert_array_equal(a, np.minimum(left, q))
        np.testing.assert_array_equal(b, np.minimum(right, q))
        stats += np.array(
            [peak_band.sum(), record.sum(), keep.sum(), (q > 0).sum()], dtype=np.int64
        )
    assert n == reference.origins and n * m == reference.stored_profiles
    assert stats[-1] == n * m - reference.empty_chains
    res = dict(
        panel=name,
        method=method,
        origins=n,
        paths=n * m,
        T=t,
        H=h,
        original_bytes=int(paths.nbytes // (2 if method == "pathfm" else 1)),
        span_bytes=int(reference.triple_bytes),
        span_small_endpoints=int(
            reference.triple_bytes if t > 256 else reference.triple_bytes_uint8_endpoints
        ),
    )
    for label, count in zip(("near_peak", "records", "capped_records"), stats[:3], strict=True):
        res[label + "_bytes"] = int(n * m * bit_bytes + 8 * count)
    print(res, flush=True)
    return res


if __name__ == "__main__":
    rows = []
    ref = pd.read_csv(HERE / "compression_forecasts.csv").query("not deduplicate")
    for r in ref.itertuples():
        if r.method == "pathfm":
            _, arr = path_inputs(r.panel, Path(sys.argv[1]))
            data = arr["pathfm"]
        else:
            data = load(r.panel, "test", "daily")
        rows.append(compare(r.panel, r.method, data, r))
    _, _, x = panel("fev_redset_5T")
    rows.append(
        compare("fev_redset_5T", "history", x, pd.read_csv(HERE / "compression.csv").iloc[0])
    )
    pd.DataFrame(rows).to_csv(HERE / "records.csv", index=False)
