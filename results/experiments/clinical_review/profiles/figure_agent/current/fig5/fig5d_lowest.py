"""Fig. 5d (optional strip): at how many sites each method has the lowest CRPS, by lead day.

Source ``data/<cadence>/fig5d_lowest.csv``: for each lead day (24-h window after the 16:30 issue)
and each of ten meter-only methods, the number of the 77 sites at which that method has the lowest
mean CRPS over the test (``lowest_sites``); sites where the lowest scores tie are counted under
``tie`` (none for the daily issue). One horizontal stack per day, summing to 77; only methods (and
ties) with a non-zero count on some day are drawn and keyed. ``median_gap_pp`` (median gap between
the lowest and second-lowest CRPS) is kept in the data file and notes: it is small. Counts describe
the observed test only, not a preferred deployment model.
"""

from _fig5 import FULL, METHOD_NAMES, F, N, axes_mm, cadence, close, data_dir, figure, read
from matplotlib.patches import Patch

NAME = "fig5d_lowest"
HEIGHT = 30.0
AX = dict(x=13.0, y=9.0, w=112.0, h=HEIGHT - 9.0 - 1.5)
KEY_X = AX["x"] + AX["w"] + 4.0
BLUE = N.ROLE["foundation"]
ORDER = ["large", "base", "c2", "cpu_uni", "cpu_kde", "cpu_sarima", "cpu_ewma", "cpu_lastweek",
         "cpu_climatology", "cpu_latest", "tie"]  # fmt: skip
FILL = {
    "large": BLUE,
    "base": F.tint(BLUE, 0.5),
    "c2": F.tint(BLUE, 0.2),
    "cpu_uni": N.ROLE["trained"],
    "cpu_kde": N.ROLE["statistical"],
    "cpu_sarima": F.tint(N.ROLE["statistical"], 0.5),
    "cpu_ewma": "#3A3A3A",
    "cpu_lastweek": "#8A8A8A",
    "cpu_climatology": "#B8B8B8",
    "cpu_latest": "#DADADA",
    "tie": "#FFFFFF",
}
NAMES = dict(METHOD_NAMES, tie="Tie")
CHECK_24H = {"day_1": (60, 0.037), "day_7": (41, 0.076)}


def main():
    cad = cadence()
    t = read(data_dir(cad) / "fig5d_lowest.csv", cad)
    t = t[t.lead_window.str.startswith("day_")].copy()
    assert set(t.method) == set(ORDER) and t.candidates.eq(10).all() and t.sites.eq(77).all()
    totals = t.groupby("lead_window").lowest_sites.sum()
    assert len(totals) == 7 and totals.eq(77).all(), totals.to_dict()
    if cad == "24h":
        for day, (count, gap) in CHECK_24H.items():
            r = t[t.lead_window == day]
            assert r.set_index("method").lowest_sites["large"] == count, day
            assert close(r.median_gap_pp.iloc[0], gap, 3), day
    shown = [m for m in ORDER if t.loc[t.method == m, "lowest_sites"].sum() > 0]

    fig = figure(FULL, HEIGHT)
    ax = axes_mm(fig, **AX)
    N.style_axis(ax)
    for k in range(1, 8):
        r = t[t.lead_window == f"day_{k}"].set_index("method").lowest_sites
        left = 0
        for m in shown:
            n = int(r.get(m, 0))
            if n:
                ax.barh(k, n, left=left, height=0.72, color=FILL[m], edgecolor=BLUE if m == "c2" else "white",
                        lw=0.3, hatch="////" if m == "tie" else None, zorder=2)  # fmt: skip
            left += n
    ax.set_ylim(7.6, 0.4)
    ax.set_yticks(range(1, 8))
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 77)
    ax.set_xticks([0, 20, 40, 60, 77])
    ax.set_xlabel("Sites with the lowest CRPS")
    ax.set_ylabel("Day after issue")
    handles = [
        Patch(
            fc=FILL[m],
            ec=BLUE if m == "c2" else "none",
            lw=0.3,
            hatch="////" if m == "tie" else None,
        )
        for m in shown
    ]
    key = fig.legend(handles, [NAMES[m] for m in shown], loc="center left", frameon=False, handlelength=1.2,
                     handleheight=0.8, labelspacing=0.35, fontsize=N.FONT["tick"],
                     bbox_to_anchor=(KEY_X / FULL, (AX["y"] + AX["h"] / 2) / HEIGHT), bbox_transform=fig.transFigure)  # fmt: skip
    assert key is not None
    keep = ["lead_window", "method", "lowest_sites", "candidates", "sites", "median_gap_pp"]
    N.save(fig, NAME, data=t[keep].round(5))


if __name__ == "__main__":
    main()
