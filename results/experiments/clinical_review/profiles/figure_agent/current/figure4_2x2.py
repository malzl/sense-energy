"""Errors across sites and for daily peaks as a 2 x 2 figure (user, 22 December 2026).

The panel with CRPS relative to mean demand against floor area is gone. All four are 81 x 66 mm
with aligned axes, written to ``out_2x2/``:

a  error_area       CRPS in kW against gross internal area, one point per site
b  peak_lead        CRPS of the daily peak by day after issue, service group and CHP
c  peak_variation   CRPS of the daily peak against its earlier variation, one point per site
d  peak_exceedance  how often demand exceeds the forecast 99th percentile

Data and marks are those of ``fig5/_fig5ab.py`` (a) and ``figures34.py`` (b to d), Chronos-3 Large
with meter history alone.
"""

import figures34 as G
from _fig5 import CHP_STATES, F2, D, cadence
from _fig5ab import STACK, UNITS, XLIM, buildings, log_y
from matplotlib.legend_handler import HandlerTuple

N = G.N
WIDTH, HEIGHT, LEFT, BOTTOM = 81.0, 66.0, 13.0, 19.5


def frame(*_, **__):
    fig = G.figure(WIDTH, HEIGHT)
    ax = G.axes_mm(fig, LEFT, BOTTOM, WIDTH - LEFT - 1.5, HEIGHT - BOTTOM - 2.5)
    N.style_axis(ax)
    return fig, ax


def symbols(fig):
    """Two rows: service groups, then CHP states with the three group symbols."""
    kw = dict(
        loc="upper center",
        frameon=False,
        borderpad=0,
        fontsize=N.FONT["tick"],
        handletextpad=0.5,
        columnspacing=1.0,
    )
    groups = [(F2.handle(g, "Reported zero")[-1],) for g in N.GROUP3_ORDER]
    first = fig.legend(groups, N.GROUP3_ORDER, bbox_to_anchor=(0.5, 7.2 / HEIGHT), ncol=3, handlelength=1.0,
                       handler_map={tuple: HandlerTuple(ndivide=None)}, **kw)  # fmt: skip
    fig.add_artist(first)
    states = [tuple(p for g in N.GROUP3_ORDER for p in F2.handle(g, s)) for s in CHP_STATES]
    fig.legend(states, [F2.LEGEND_NAMES[s] for s in CHP_STATES], bbox_to_anchor=(0.5, 3.6 / HEIGHT), ncol=3, handlelength=2.7,
               handler_map={tuple: HandlerTuple(ndivide=3, pad=0.0)}, **kw)  # fmt: skip


def area():
    b = buildings(cadence())
    known, missing = b[b.floor_m2.notna()], b[b.floor_m2.isna()]
    fig = G.figure(WIDTH, HEIGHT)
    strip = 9.0
    ax = G.axes_mm(fig, LEFT, BOTTOM, WIDTH - LEFT - 1.5 - strip - 3.0, HEIGHT - BOTTOM - 2.5)
    st = G.axes_mm(fig, WIDTH - 1.5 - strip, BOTTOM, strip, HEIGHT - BOTTOM - 2.5)
    N.style_axis(ax)
    ax.set_xscale("log")
    for z, group in enumerate(STACK):
        for state in CHP_STATES:
            for where, d, x in ((ax, known, "floor_m2"), (st, missing, "strip_x")):
                p = d[d.group.eq(group) & d.chp.eq(state)]
                if len(p):
                    F2.mark(where, p[x], p.crps_kw, group, state, zorder=3 + z, clip_on=where is ax)
    ax.set_xlim(*XLIM)
    D.log_axis(ax.xaxis, 3, 5)
    log_y(ax, "kw")
    ax.set(xlabel=N.LABELS["floor_area"], ylabel="CRPS of half-hours (kW)")
    for side in ("top", "right", "left"):
        st.spines[side].set_visible(False)
    st.set_xlim(-1, 1)
    log_y(st, "kw")
    st.tick_params(axis="y", which="both", left=False, labelleft=False)
    st.set_xticks([0])
    st.set_xticklabels(["Not\nreported"], linespacing=0.95)
    st.tick_params(axis="x", length=0)
    symbols(fig)
    assert b.crps_kw.between(*UNITS["kw"]["lim"]).all()
    N.save(fig, "error_area")


def restyle():
    """The figures34 panels at the new size: same data and marks, keys moved below the axes."""
    save = N.save
    G.frame = frame

    def resized(fig, name, **kw):
        for old in list(fig.legends):
            y = 7.2 if name == "peak_lead" else 6.5
            old.set_bbox_to_anchor((0.55, y / HEIGHT), transform=fig.transFigure)
        if name == "peak_variation":
            symbols(fig)
            fig.axes[0].set_xlabel(
                "Variation of past daily peaks\n(standard deviation, % of mean peak)",
                linespacing=1.05,
            )
        save(fig, name, **kw)

    N.save = resized
    for draw in (G.peak_lead, G.peak_variation, G.exceedance):
        draw()
    N.save = save


if __name__ == "__main__":
    N.OUT = G.HERE / "out_2x2"
    area()
    restyle()
