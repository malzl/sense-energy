"""Supplementary Fig. 3a. Correlation of daily errors at different distances."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

ROWS = ["under_10", "10_to_50", "50_or_more", "all"]


def main():
    df = pd.read_csv(N.DRAFT / "proximity/dependence.csv").set_index(["inputs", "group"])
    fig, axes = F.axes_row("half", 54, 2, left=16, top=8.5, bottom=11, gap=5, right=3.0)
    out = []
    for ax, key, label in zip(
        axes, ("flag", "temp"), ("Calendar", "Calendar and\ntemperature forecast"), strict=True
    ):
        frame = df.loc[key].loc[ROWS].copy()
        assert frame.pairs.to_list() == [117, 464, 2343, 2924]
        np.testing.assert_allclose(
            frame["mean"].to_numpy()[:3] @ frame.pairs.to_numpy()[:3] / 2924,
            frame.loc["all", "mean"],
            atol=1.0e-10,
        )
        nums = [0.093, 0.126, 0.093, 0.098] if key == "flag" else [0.058, 0.072, 0.042, 0.047]
        np.testing.assert_array_equal(frame["mean"].round(3), nums)
        N.style_axis(ax, grid="x")
        F.estimate_rows(ax, frame["mean"], frame.lo, frame.hi)
        F.row_axis(ax, ["<10 km", "10 to <50 km", "≥50 km", "all pairs"])
        F.facet_header(ax, label)
        ax.set_xlim(0, 0.162)
        ax.set_xticks([0, 0.05, 0.1, 0.15], ["0", "0.05", "0.10", "0.15"])
        assert frame.hi.max() < 0.162 and frame.lo.min() > 0
        out.append(frame.reset_index().assign(inputs=key))
    axes[1].tick_params(axis="y", labelleft=False)
    F.span_xlabel(axes, N.LABELS["error_correlation"])
    N.save(fig, "spatial_dependence", data=pd.concat(out, ignore_index=True))


if __name__ == "__main__":
    main()
