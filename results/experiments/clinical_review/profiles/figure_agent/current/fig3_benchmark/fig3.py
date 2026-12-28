"""Fig. 3a,b: CRPS and MAE of six forecasts on each day of the week after issue.

    .venv/bin/python fig3.py [--without-timexer]

a  mean CRPS with pointwise 95% intervals, 111 x 60 mm (two thirds of the text width)
b  MAE of the median forecast, 54 x 60 mm (one third), same axes height and symbols

Scores: ``../data/24h/benchmark_by_service.csv`` for the published methods and
``data/benchmark_added.csv`` for TimeXer, both 399 daily issues at 16:30, 9,584,082 cases per
method, % of each site's mean demand during estimation, sites weighted equally.
Colour gives the kind of method (rule, statistical, fitted, pretrained). Line and marker separate
two methods of one kind. Direct labels sit in a, in the order of the scores on day 7.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

from _current_fig45 import DAYS, MEAN_DEMAND, N, axes_mm, figure, np, pd, use_out  # noqa: E402

use_out(HERE)
ROLE = N.ROLE
HEIGHT, WIDE, NARROW = 60.0, 111.0, 54.0
BOTTOM, TOP = 10.0, 2.0
# key, label, colour, line, marker, filled
METHODS = [
    ("cpu_lastweek", "Previous week", "#8A8A8A", (0, (1.0, 1.2)), "p", False),
    ("cpu_ewma", "Eight-week weighted mean", "#3A3A3A", (0, (4.0, 1.4, 1.0, 1.4)), "p", True),
    ("cpu_sarima", "SARIMA", ROLE["statistical"], (0, (2.4, 1.2)), "h", True),
    ("cpu_uni", "LightGBM", ROLE["trained"], (0, (3.2, 1.6)), "D", False),
    ("timexer_history", "TimeXer", ROLE["trained"], "-", "D", True),
    ("large", "Chronos-3 Large", ROLE["foundation"], "-", "D", True),
]
STEP = 0.085  # horizontal offset between methods in a (days)
SCALE = {"p": 1.05, "h": 1.0, "D": N.MARKER_SCALE["D"]}
GAP = 2.75  # least distance between direct labels (mm)


def scores(methods):
    files = [HERE.parent / "data/24h/benchmark_by_service.csv", HERE / "data/benchmark_added.csv"]
    s = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    s = s[s.service.eq("All") & s.method.isin([m[0] for m in methods])]
    assert s.refresh_hours.eq(24).all() and s.period.eq("test").all() and s.levels.eq(103).all()
    assert s[s.lead_window.eq("week")].forecasts.eq(9_584_082).all()
    s = s[s.lead_window.isin(DAYS)].copy()
    s["day"] = s.lead_window.str[4:].astype(int)
    assert len(s) == 7 * len(methods)
    return s.sort_values(["method", "day"]).set_index("method")


def draw(ax, x, y, m):
    _, _, colour, line, marker, filled = m
    ax.plot(x, y, color=colour, ls=line, lw=N.LW["secondary"], solid_capstyle="butt", zorder=3)
    ax.plot(
        x,
        y,
        ls="none",
        marker=marker,
        ms=N.MARKER * SCALE[marker],
        mfc=colour if filled else N.OPEN_FACE,
        mec=colour,
        mew=0.0 if filled else N.OPEN_EDGE * 0.85,
        zorder=4,
    )


def frame(ax, limits, ticks, label):
    N.style_axis(ax, grid="y")
    ax.set_xlim(0.6, 7.4)
    ax.set_xticks(range(1, 8))
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.set_xlabel("Day after issue")
    ax.set_ylabel(f"{label} ({MEAN_DEMAND})")


def spread(y, gap):
    """Move labels apart by the least total shift, keeping their order."""
    order = np.argsort(y)
    z = np.sort(np.asarray(y, float))
    for _ in range(500):
        d = np.diff(z)
        tight = np.flatnonzero(d < gap - 1e-9)
        if not len(tight):
            break
        for i in tight:
            push = (gap - (z[i + 1] - z[i])) / 2
            z[i] -= push
            z[i + 1] += push
    out = np.empty_like(z)
    out[order] = z
    return out


def crps(s, methods):
    limits = (7.0, 17.5)
    fig = figure(WIDE, HEIGHT)
    h = HEIGHT - BOTTOM - TOP
    ax = axes_mm(fig, x=11.5, y=BOTTOM, w=WIDE - 11.5 - 33.0, h=h)
    frame(ax, limits, [8, 10, 12, 14, 16], "CRPS")
    middle = (len(methods) - 1) / 2
    ends = []
    for i, m in enumerate(methods):
        d = s.loc[m[0]]
        x = d.day + (i - middle) * STEP
        ax.vlines(x, d.crps_lo95, d.crps_hi95, color=m[2], lw=N.LW["reference"], zorder=2)
        draw(ax, x, d.crps_pct, m)
        assert limits[0] < d.crps_lo95.min() and d.crps_hi95.max() < limits[1], m[0]
        ends.append(d.crps_pct.iloc[-1])
    unit = (limits[1] - limits[0]) / h
    for y, m in zip(spread(ends, GAP * unit), methods, strict=True):
        ax.text(7.62, y, m[1], ha="left", va="center", fontsize=N.FONT["tick"], clip_on=False)
    keep = ["day", "crps_pct", "crps_lo95", "crps_hi95"]
    N.save(fig, "benchmark_crps", data=s[keep].reset_index().round(4))


def mae(s, methods):
    limits = (10.0, 20.75)
    fig = figure(NARROW, HEIGHT)
    ax = axes_mm(fig, x=11.5, y=BOTTOM, w=NARROW - 11.5 - 2.0, h=HEIGHT - BOTTOM - TOP)
    frame(ax, limits, [10, 12, 14, 16, 18, 20], "MAE")
    for m in methods:
        d = s.loc[m[0]]
        assert limits[0] < d.mae_pct.min() and d.mae_pct.max() < limits[1], m[0]
        draw(ax, d.day, d.mae_pct, m)
    N.save(fig, "benchmark_mae", data=s[["day", "mae_pct"]].reset_index().round(4))


def placeholder():
    """An empty frame for the panels still to be chosen. Remove before submission."""
    from matplotlib.patches import Rectangle

    fig = figure(168.0, 48.0)
    ax = axes_mm(fig, x=0, y=0, w=168.0, h=48.0)
    ax.axis("off")
    ax.set(xlim=(0, 168), ylim=(0, 48))
    ax.add_patch(
        Rectangle((0.4, 0.4), 167.2, 47.2, fill=False, ec="#A6A6A6", lw=0.6, ls=(0, (4, 3)))
    )
    ax.text(84, 24, "Placeholder", ha="center", va="center", fontsize=7, color="#7A7A7A")
    N.save(fig, "benchmark_placeholder")


if __name__ == "__main__":
    use = METHODS
    if "--without-timexer" in sys.argv:
        use = [m for m in METHODS if m[0] != "timexer_history"]
    table = scores(use)
    crps(table, use)
    mae(table, use)
    placeholder()
