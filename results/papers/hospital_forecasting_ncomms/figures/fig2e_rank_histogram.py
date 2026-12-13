"""Figure 2e: rank of the ERA5 value among the 51 ensemble members, before and after calibration.

ECMWF 51-member ensemble (IFS open data), 00 UTC runs for the test target days 1 June 2025 to
8 May 2026, steps 24 to 48 h, 2-m temperature at the 77 sites: 129,283 cases (site, run and step).
Rank 1: the ERA5 value lies below all members; rank 52: above all members; ties broken at random.
A calibrated ensemble gives equal shares (100/52 = 1.92%, dashed line). Raw: the members as issued.
Calibrated: EMOS on the previous 30 runs and ensemble copula coupling. Shares pool all cases.
"""

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd


def main():
    table = pd.read_csv(P.WEATHER_CAL / "rank_histograms.csv")
    table = table.loc[table.step.eq("all")].pivot(index="rank", columns="method", values="count")
    assert len(table) == 52 and table.sum().eq(129283).all()
    share = 100 * table / table.sum()
    rank = share.index.to_numpy() + 1
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    edges = np.append(rank - 0.5, rank[-1] + 0.5)
    for method, color, name in (
        ("raw", F.RAW_COLOR, F.RAW_NAME),
        ("ecc", F.CALIBRATED_COLOR, F.CALIBRATED_NAME),
    ):
        ax.stairs(
            share[method],
            edges,
            baseline=None,
            color=color,
            linewidth=P.st.LINEWIDTH["primary"],
            label=name,
        )
    P.st.reference_line(ax, 100 / len(share))
    ax.set(
        xlim=(0, 53),
        xticks=[1, 13, 26, 39, 52],
        ylim=(0, 12),
        xlabel="Rank of the ERA5 value among the 51 members",
        ylabel="Share of cases (%)",
    )
    P.st.style_axis(ax, grid="y")
    F.finish(fig, ax, lowercase=False)
    data = pd.DataFrame(
        {
            "rank": rank,
            "raw_pct": share["raw"].to_numpy(),
            "calibrated_pct": share["ecc"].to_numpy(),
            "raw_cases": table["raw"].to_numpy(),
            "calibrated_cases": table["ecc"].to_numpy(),
            "equal_share_pct": 100 / len(share),
        }
    )
    outer = data.loc[data["rank"].isin([1, 52]), ["raw_pct", "calibrated_pct"]].sum()
    print(data.round(2).iloc[[0, 1, 25, 50, 51]].to_string(index=False))
    print("share in the two outer ranks (expected 3.85):", outer.round(2).to_dict())
    print(
        "largest share / equal share:",
        (data[["raw_pct", "calibrated_pct"]].max() / (100 / 52)).round(2).to_dict(),
    )
    P.save(fig, "fig2e_rank_histogram", data=data.round(4))


if __name__ == "__main__":
    main()
