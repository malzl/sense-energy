"""Fig. 5a: site CRPS against gross internal area, with the reported CHP state.

One mark per site (77). Horizontal: 2023/24 ERIC gross internal area (m², log scale, rounded to
three significant figures), 62 sites. Vertical: mean normalised CRPS of the day-ahead Chronos-3
Large forecast with calendar and issued temperature (103 levels), 1 June 2025-8 May 2026, log
scale shared with b. Marks are monochrome by CHP state (brief): filled black circle for reported
zero units (46), open circle for reported units (11), grey cross for unknown (5 with area). The 15
sites without a usable area (all other clinical, all CHP unknown) sit in a detached strip on the
same vertical scale, spread horizontally only to avoid overlap. No fitted line.
"""

import numpy as np
import pandas as pd
from _fig5 import (
    AREA_LABEL,
    AX_H,
    AX_Y,
    CHP,
    CRPS_LABEL,
    CRPS_LIM,
    CRPS_TICKS,
    HALF,
    KEY_Y,
    ROW1_H,
    F,
    N,
    axes_mm,
    figure,
    key,
    log_axis,
    points,
)
from scipy.stats import spearmanr

NAME = "fig5a_area"
AX = dict(x=13.0, w=51.0)
STRIP = dict(x=AX["x"] + AX["w"] + 3.2, w=8.5)
ORDER = ["Reported zero", "Reported units", "Unknown"]  # drawing order: open marks above filled


def mark(ax, x, y, state, **kw):
    _, style = CHP[state]
    size = F.marker_size("o") * (1.15 if state == "Unknown" else 1.0)
    ax.plot(x, y, ls="none", ms=size, clip_on=False, zorder=3 + ORDER.index(state), **style, **kw)


def main():
    d = points()
    known, missing = d[d.floor_m2.notna()], d[d.floor_m2.isna()].sort_values("crps")
    rho_norm = spearmanr(known.floor_m2, known.crps)[0]
    rho_kwh = spearmanr(known.floor_m2, known.crps_kwh)[0]
    print(
        f"Spearman area vs normalised CRPS {rho_norm:.3f}; vs CRPS in kWh {rho_kwh:.3f} (62 sites)"
    )

    fig = figure(HALF, ROW1_H)
    ax = axes_mm(fig, AX["x"], AX_Y, AX["w"], AX_H)
    N.style_axis(ax)
    for state in ORDER:
        s = known[known.chp == state]
        mark(ax, s.floor_m2_3sf, s.crps, state)
    log_axis(ax, "x", (300, 2.4e5), [1e3, 1e4, 1e5], fmt="{:,.0f}")
    log_axis(ax, "y", CRPS_LIM, CRPS_TICKS)
    ax.set_xlabel(AREA_LABEL)
    ax.set_ylabel(CRPS_LABEL)

    # Detached strip: sites without a usable area, same vertical scale, no horizontal meaning.
    st = axes_mm(fig, STRIP["x"], AX_Y, STRIP["w"], AX_H)
    for side in ("top", "right", "left"):
        st.spines[side].set_visible(False)
    offsets = np.tile([-0.45, 0.0, 0.45], 5)[: len(missing)]
    for (_, r), dx in zip(missing.iterrows(), offsets, strict=True):
        mark(st, dx, r.crps, r.chp)
    st.set_xlim(-1, 1)
    log_axis(st, "y", CRPS_LIM, CRPS_TICKS)
    st.tick_params(axis="y", which="both", left=False, labelleft=False)
    st.set_xticks([0])
    st.set_xticklabels(["Not\nreported"], linespacing=0.95)
    st.tick_params(axis="x", length=0)

    key(
        fig,
        AX["x"] - 1.0,
        KEY_Y,
        [(dict(ms=F.marker_size("o"), **CHP[s][1]), CHP[s][0]) for s in ORDER],
    )

    out = pd.concat(
        [
            known.assign(area_reported=True, strip_x=np.nan),
            missing.assign(area_reported=False, strip_x=offsets),
        ]
    )
    out = out[["area_reported", "floor_m2_3sf", "chp", "crps", "strip_x"]].rename(
        columns={"floor_m2_3sf": "floor_m2_3sf", "chp": "chp_state", "crps": "crps_pct_of_mean"}
    )
    out["crps_pct_of_mean"] = out.crps_pct_of_mean.round(2)
    out = out.sort_values(
        ["area_reported", "floor_m2_3sf", "crps_pct_of_mean"], ascending=[False, True, True]
    )
    N.save(fig, NAME, data=out)


if __name__ == "__main__":
    main()
