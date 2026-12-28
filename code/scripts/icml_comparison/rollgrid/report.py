"""Generate compact summaries with one row per source and time grid."""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
import numpy as np
import pandas as pd
from evaluate import interval, weights
from run_grid import HOURS, INITIAL, ORIGINS, OUT, PANELS

REFERENCES = (
    "direct",
    "slots24",
    "slots48",
    "seasonal",
    "ridge",
    "control_choice",
    "frozen",
    "two_scales",
    "per_series",
    "original",
)


def summarize(name):
    df = pd.read_csv(OUT / f"{name}_choices.csv")
    pairs = pd.read_csv(OUT / f"{name}_pairs.csv")
    rows = []
    for variant, group in df.groupby("variant", sort=False):
        for r in [*HOURS, 0]:
            data = group[group.grid_hours == r] if r else group
            assert len(data) == (1 if r else len(HOURS)) * (len(ORIGINS) - INITIAL)
            means = data.groupby("origin").mean(numeric_only=True)
            np.testing.assert_array_equal(means.index, np.arange(INITIAL, len(ORIGINS)))
            new = means.rolling_crps.to_numpy()
            for reference in REFERENCES:
                ref = means[reference + "_crps"].to_numpy()
                gain = 100 * (1 - new.mean() / ref.mean())
                w = weights(len(new), 8)
                low, high = interval(100 * (1 - (w @ new) / (w @ ref)))
                if r:
                    row = pairs[
                        (pairs.grid_hours == r)
                        & (pairs.variant == variant)
                        & (pairs.method == "rolling")
                        & (pairs.reference == reference)
                    ].iloc[0]
                    np.testing.assert_allclose(
                        [gain, low, high], [row.gain, row.lo8, row.hi8], atol=1e-10
                    )
                rows.append(
                    dict(
                        source=name,
                        variant=variant,
                        grid=str(r) if r else "equal",
                        reference=reference,
                        reference_crps=ref.mean(),
                        chosen_crps=new.mean(),
                        gain=gain,
                        low=low,
                        high=high,
                    )
                )
    return rows


if __name__ == "__main__":
    df = pd.DataFrame([row for name in PANELS for row in summarize(name)])
    df.to_csv(OUT / "overview.csv", index=False)
    print(
        df.query("variant=='matched'")
        .pivot(index=["source", "grid"], columns="reference", values="gain")
        .round(2)
        .to_string()
    )
