"""Intervals of nonnegative hourly prices that favour each fixed time in hindsight."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[5] / "results/experiments/icml_comparison/followup/waiting"


def fee_ranges(curve):
    hours = curve.hours.to_numpy()
    errors = curve.absolute.to_numpy()
    assert np.all(np.diff(hours) > 0)
    for i, t in enumerate(hours):
        later = hours > t
        earlier = hours < t
        low = max([0.0, *((errors[i] - errors[later]) / (hours[later] - t))])
        high = min([np.inf, *((errors[earlier] - errors[i]) / (t - hours[earlier]))])
        if high >= low:
            probe = low + 1 if np.isinf(high) else (low + high) / 2
            assert np.isclose((errors + hours * probe).min(), errors[i] + t * probe)
            yield dict(
                data=curve.data.iloc[i], time=curve.time.iloc[i], delay=t, low=low, high=high
            )


if __name__ == "__main__":
    curve = pd.read_csv(OUT / "volumes.csv")
    out = []
    for _, frame in curve.groupby("data"):
        table = pd.DataFrame(fee_ranges(frame))
        np.testing.assert_allclose(table.high.to_numpy()[1:], table.low.to_numpy()[:-1])
        assert table.low.iloc[-1] == 0 and np.isinf(table.high.iloc[0])
        out.append(table)
    pd.concat(out).to_csv(OUT / "fee_ranges.csv", index=False)
