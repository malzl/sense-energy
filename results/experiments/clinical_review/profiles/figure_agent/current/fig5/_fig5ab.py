"""Fig. 5a and 5b: the same 77 sites in two units, against gross internal area.

Source (local only) ``rolling/private/figure_brief/<cadence>/fig5ab_buildings.csv``: service group,
2023/24 gross internal area (m²), CHP state and the site's mean CRPS of the history-only
Chronos-3 Large forecast over the first 24 elapsed hours, in kW (a) and in % of the site's mean
grid demand during estimation (b). 62 sites with a measured area on a log x axis (identical in a
and b); the other 15 in a detached strip with the same deterministic offsets in both panels
(ordered by normalised CRPS). Log y axes in natural units with separate ranges. No trend line.
Key: service groups under a, CHP states under b (one key per encoding, Figure 2d's symbols).
"""

from _fig5 import (
    CHP_STATES,
    F2,
    GROUP,
    HALF,
    MEAN_DEMAND,
    PRIVATE,
    D,
    N,
    axes_mm,
    figure,
    first_day_mean,
    np,
    pd,
    private_dir,
    read,
)
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.stats import spearmanr

HEIGHT = 56.0
AX = dict(x=13.0, y=15.2, w=51.0, h=HEIGHT - 15.2 - 2.0)
STRIP = dict(x=AX["x"] + AX["w"] + 3.2, w=8.5)
XLIM = (250, 260_000)
UNITS = {
    "kw": dict(col="crps_kw", label="CRPS (kW)", lim=(0.02, 200.0), ticks=[0.1, 1, 10, 100]),
    "pct": dict(
        col="crps_pct", label=f"CRPS ({MEAN_DEMAND})", lim=(1.2, 30.0), ticks=[2, 5, 10, 20]
    ),
}
RHO_24H = {"kw": 0.885, "pct": -0.217}
STACK = ["other inpatient", "acute", "other clinical"]  # drawing order of Figure 2d


def buildings(cad: str) -> pd.DataFrame:
    b = read(private_dir(cad) / "fig5ab_buildings.csv", cad)
    b["group"] = b.group.map(GROUP)
    assert len(b) == 77 and b.group.notna().all() and set(b.chp) <= set(CHP_STATES)
    assert b.group.value_counts().reindex(N.GROUP3_ORDER).tolist() == [11, 26, 40]
    known = b[b.floor_m2.notna()]
    assert len(known) == 62 and known.chp.value_counts().reindex(CHP_STATES).tolist() == [11, 46, 5]
    assert np.isclose(b.crps_pct.mean(), first_day_mean(cad)), (
        "site mean differs from Fig. 4a day 1"
    )
    missing = b[b.floor_m2.isna()].sort_values("crps_pct").copy()
    missing["strip_x"] = np.tile([-0.45, 0.0, 0.45], 6)[: len(missing)]
    return pd.concat([known.assign(strip_x=np.nan), missing])


def log_y(ax, unit):
    u = UNITS[unit]
    ax.set_yscale("log")
    ax.set_ylim(*u["lim"])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(u["ticks"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def draw(unit: str, name: str, cad: str) -> None:
    u = UNITS[unit]
    b = buildings(cad)
    known, missing = b[b.floor_m2.notna()], b[b.floor_m2.isna()]
    lo, hi = u["lim"]
    assert lo < b[u["col"]].min() and b[u["col"]].max() < hi
    rho = spearmanr(known.floor_m2, known[u["col"]])[0]
    if cad == "24h":
        assert round(rho, 3) == RHO_24H[unit], rho
    fig = figure(HALF, HEIGHT)
    ax = axes_mm(fig, AX["x"], AX["y"], AX["w"], AX["h"])
    N.style_axis(ax)
    ax.set_xscale("log")
    for z, group in enumerate(STACK):
        for state in CHP_STATES:
            p = known[known.group.eq(group) & known.chp.eq(state)]
            if len(p):
                F2.mark(ax, p.floor_m2, p[u["col"]], group, state, zorder=3 + z)
    ax.set_xlim(*XLIM)
    D.log_axis(ax.xaxis, 3, 5)
    log_y(ax, unit)
    ax.set_xlabel(N.LABELS["floor_area"])
    ax.set_ylabel(u["label"])

    st = axes_mm(fig, STRIP["x"], AX["y"], STRIP["w"], AX["h"])
    for side in ("top", "right", "left"):
        st.spines[side].set_visible(False)
    for state in CHP_STATES:
        for group in STACK:
            p = missing[missing.group.eq(group) & missing.chp.eq(state)]
            if len(p):
                F2.mark(st, p.strip_x, p[u["col"]], group, state, zorder=3, clip_on=False)
    st.set_xlim(-1, 1)
    log_y(st, unit)
    st.tick_params(axis="y", which="both", left=False, labelleft=False)
    st.set_xticks([0])
    st.set_xticklabels(["Not\nreported"], linespacing=0.95)
    st.tick_params(axis="x", length=0)

    kw = dict(frameon=False, handletextpad=0.5, columnspacing=1.0, bbox_transform=fig.transFigure)
    y = (N.LEGEND_ROW + 0.3) / HEIGHT
    if unit == "kw":  # service groups
        handles = [(F2.handle(g, "Reported zero")[-1],) for g in N.GROUP3_ORDER]
        fig.legend(handles, N.GROUP3_ORDER, loc="upper center", bbox_to_anchor=(0.5, y), ncol=3,
                   handlelength=1.0, handler_map={tuple: HandlerTuple(ndivide=None)}, **kw)  # fmt: skip
    else:  # CHP states, one entry per state with the three group symbols
        handles = [
            tuple(p for g in N.GROUP3_ORDER for p in F2.handle(g, st_)) for st_ in CHP_STATES
        ]
        fig.legend(handles, [F2.LEGEND_NAMES[s] for s in CHP_STATES], loc="upper center",
                   bbox_to_anchor=(0.5, y), ncol=3, handlelength=3.2,
                   handler_map={tuple: HandlerTuple(ndivide=3, pad=0.0)}, **kw)  # fmt: skip

    rounded = b.floor_m2.map(lambda v: float(f"{v:.3g}") if pd.notna(v) else np.nan)
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    PRIVATE.chmod(0o700)
    per_site = b.assign(floor_m2=rounded)[["group", "floor_m2", "chp", u["col"], "strip_x"]]
    path = PRIVATE / f"{name}_sites.csv"
    per_site.sort_values(["group", "floor_m2", u["col"]]).round(4).to_csv(path, index=False)
    path.chmod(0o600)
    summary = (
        b.assign(area_reported=b.floor_m2.notna())
        .groupby(["group", "chp", "area_reported"])
        .size()
        .rename("sites")
        .reset_index()
    )
    # Public file: counts and the rank correlation only (no site values, not even medians).
    summary["spearman_area_62"] = round(rho, 4)
    N.save(fig, name, data=summary)
    print(f"{name}: Spearman with area over 62 sites {rho:+.3f}")
