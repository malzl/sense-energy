"""Supplementary Fig. 3b. Paired forecast comparisons for the pooled ridge model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402


def main():
    data = N.DRAFT / "proximity"
    weather = (
        pd.read_csv(data / "local_weather/comparison.csv")
        .query("block_days == 14 and model == 'local'")
        .set_index("reference")
    )
    meters = (
        pd.read_csv(data / "peers/comparison.csv").query("reference == 'local'").set_index("model")
    )
    sources = [
        weather.loc["mean"],
        weather.loc["permuted"],
        meters.loc["geographic"],
        meters.loc["covariance"],
    ]
    labels = [
        "local vs mean\ntemperature forecast",
        "local vs permuted\ntemperature forecast",
        "add nearby\nmeter readings",
        "add readings by\npast covariance",
    ]
    df = pd.DataFrame(sources).rename_axis("comparison").reset_index()
    df["row"] = [v.replace("\n", " ") for v in labels]
    df["model"] = ["local", "local", "geographic", "covariance"]
    df["reference"] = ["mean", "permuted", "local", "local"]
    df["block_days"] = 14
    df["test_days"] = 340
    df["train_site_days"] = 52678
    assert df.slots.eq(1199016).all() and df.sites.eq(77).all() and df.draws.eq(3999).all()
    np.testing.assert_allclose(weather.loc["mean", "crps"], df.reference_crps.iloc[2:])
    np.testing.assert_allclose(df.change, df.crps - df.reference_crps, atol=1.0e-10)
    np.testing.assert_array_equal(df.change.round(4), [-0.0104, -0.0195, 0.0006, 0.0010])
    fig, ax = N.panel("half", 54, left=23.5, top=8.5, bottom=11, right=3.2)
    N.style_axis(ax, grid="x")
    F.facet_header(ax, "Pooled ridge regression")
    N.reference(ax, x=0)
    F.estimate_rows(ax, df.change, df.lo, df.hi)
    F.row_axis(ax, labels)
    ax.set_xlim(-0.031, 0.011)
    assert df.lo.min() > -0.031 and df.hi.max() < 0.011
    ax.set_xticks([-0.03, -0.02, -0.01, 0, 0.01], ["−0.03", "−0.02", "−0.01", "0", "0.01"])
    ax.set_xlabel(N.LABELS["crps_change"])
    N.save(fig, "spatial_forecasts", data=df)


if __name__ == "__main__":
    main()
