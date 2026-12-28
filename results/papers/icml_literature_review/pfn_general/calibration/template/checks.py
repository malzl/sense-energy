"""Lightweight tests for temporal leakage and aggregate consistency."""

import numpy as np
import pandas as pd
from evaluate import HERE, predictions


def time_order():
    # Earlier forecasts must be invariant if the issue time and all later data
    # are removed. Check every synthetic date, allowing missing observations.
    rng = np.random.default_rng(413)
    for h, p, skip in [(48, 336, 15), (24, 24, 0), (24, 48, 0), (8, 1, 0), (28, 7, 0), (12, 7, 0)]:
        starts = 4 * p + skip + h * np.arange(32)
        hist = rng.normal(size=(4, starts[-1] - skip))
        ok = rng.random((4, len(starts) - 1)) > 0.2
        ok[:, starts[:-1] + h > starts[-1] - skip] = False
        obs = rng.normal(size=(4, len(starts) - 1, h))
        obs[~ok] = np.nan
        orig = predictions(hist, starts, h, p, skip, obs, ok)
        for t in range(1, len(starts)):
            # Exclude partially observed blocks from all prefix forecasts.
            valid = ok[:, :t] & (starts[:t] + h <= starts[t] - skip)
            y = obs[:, :t].copy()
            y[~valid] = np.nan
            q = predictions(hist[:, : starts[t] - skip], starts[: t + 1], h, p, skip, y, valid)
            for k in q:
                np.testing.assert_allclose(q[k], orig[k][:, : t + 1], rtol=1.0e-10, atol=1.0e-10)
    print("All truncated prefixes returned exactly the earlier predictions.")


def score_tables():
    df = pd.read_csv(HERE / "public_classical_transfer_raw.csv")
    assert df.name.nunique() == 24 and df.family.nunique() == 18
    assert df.loc[df.method == "PathFM", "cases"].sum() == 2222
    table = pd.read_csv(HERE / "Public_classical_transfer.csv")
    for metric, seg in table.groupby("metric"):
        raw = df.pivot(index="name", columns="method", values=metric)
        avg = np.log(raw.clip(lower=1.0e-12)).mean(0)
        effect = 100 * (1 - np.exp(avg.loc[seg.method].values - avg.loc[seg.reference].values))
        np.testing.assert_allclose(seg.gain, effect, atol=1.0e-5)
    print("All public results agree with the per-task scores.")
    rows = []
    for src, style, counts in [
        ("Public", "classical", [24, 2222, 16]),
        ("SENSE", "classical", [77, 1540, 28]),
        ("SENSE", "weather", [77, 1540, 28]),
    ]:
        df = pd.read_csv(HERE / f"{src}_{style}_transfer.csv")
        assert (df[["units", "cases", "draws"]].values == counts).all()
        for label in ["Full", "Capped"] if style == "classical" else ["Weather"]:
            for template in ["Ridge", "History", "Seasonal", "PathFM"]:
                a = df[
                    (df.method == f"{label} {template} exact")
                    & (df.reference == f"{label} {template} ranks")
                ]
                assert len(a) == 9 and a[a.metric == "step"].gain.item() == 0
                rows.append(a)
    out = pd.concat(rows)
    out.to_csv(HERE / "comparisons.csv", index=False)
    print(
        out[out.metric == "ramp"][["source", "method", "gain", "lo", "hi", "wins"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    time_order()
    score_tables()
