"""Fig. 2b (old 2a): mean grid demand at each site by site type.

One mark per site (77), columns by site group, mean grid demand (kW, June 2023 to May 2025, the
original calculation; ``old.sites`` reproduces the frozen data) on the log vertical axis shared
with c and d. Marks carry the CHP state of the common key (ring = CHP units reported, filled =
zero reported, open = unknown; 11, 46 and 20 sites). Marks that would overlap are moved sideways
by a deterministic swarm on print-size distances (no jitter): vertical positions are exact.

The earlier panel's split of the 26 other inpatient sites (4 community hospitals with beds,
19 mental health, 3 mixed or other) no longer fits a 54 mm panel as separate columns; it stays
in the text and caption (see NOTES.md).
"""

import numpy as np
import pandas as pd
from _fig2_shared import (
    CHP_STATES,
    DRAW_ORDER,
    OLD,
    TEXT,
    N,
    mark,
    mm_scale,
    private_csv,
    radius_mm,
    row_panel,
    sites,
    summary,
)

NAME = "fig2b_services"
COLUMNS = {"acute": 0, "other inpatient": 1, "other clinical": 2}
TICKS = ["Acute\nhospitals", "Other\ninpatient", "Other\nclinical"]
XLIM = (-0.56, 2.56)
GAP = 0.12  # mm between marks
HALF_WIDTH = 6.2  # mm: widest allowed swarm half-width (columns are ~12.3 mm apart)


def swarm(y_mm: np.ndarray, r_mm: np.ndarray) -> np.ndarray:
    """Sideways offsets (mm) so that no two marks overlap; points placed bottom to top, each at
    the feasible offset nearest the column centre (ties alternate sides)."""
    order = np.argsort(y_mm, kind="stable")
    steps = np.arange(0.0, HALF_WIDTH + 1e-9, 0.04)
    x = np.full(len(y_mm), np.nan)
    placed: list[int] = []
    flip = 1.0
    for i in order:
        for s in steps:
            options = [0.0] if s == 0 else [flip * s, -flip * s]
            ok = None
            for c in options:
                if all(
                    np.hypot(c - x[j], y_mm[i] - y_mm[j]) >= r_mm[i] + r_mm[j] + GAP for j in placed
                ):
                    ok = c
                    break
            if ok is not None:
                x[i] = ok
                if ok:
                    flip = -flip
                break
        else:  # pragma: no cover
            raise RuntimeError("swarm wider than the column")
        placed.append(i)
    return x


def main():
    s = sites()
    fig, ax = row_panel()
    ax.set_xlim(*XLIM)
    w_mm, h_mm = mm_scale(fig, ax)
    mm_per_unit = w_mm / (XLIM[1] - XLIM[0])
    lo, hi = ax.get_ylim()
    mm_per_decade = h_mm / np.log10(hi / lo)

    frames = []
    for group in N.GROUP3_ORDER:
        g = s[s.group.eq(group)].copy()
        y_mm = np.log10(g.mean_kw.to_numpy()) * mm_per_decade
        r = np.array([radius_mm(group, st) for st in g.chp])
        g["offset_mm"] = swarm(y_mm, r)
        g["x"] = COLUMNS[group] + g.offset_mm / mm_per_unit
        frames.append(g)
    p = pd.concat(frames)
    assert p.offset_mm.abs().max() <= HALF_WIDTH
    for z, group in enumerate(DRAW_ORDER):
        for state in CHP_STATES:
            q = p[p.group.eq(group) & p.chp.eq(state)]
            if len(q):
                mark(ax, q.x, q.mean_kw, group, state, zorder=3 + z)
    ax.set_xticks(range(3), TICKS, fontsize=TEXT, linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=2.0)
    ax.spines["bottom"].set_visible(False)

    # The earlier panel's data (exact values, sorted within each group).
    earlier = pd.read_csv(OLD / "out/fig2a_services_data.csv")
    for group, part in p.groupby("group"):
        np.testing.assert_allclose(
            np.sort(part.mean_kw.round(4)),
            np.sort(earlier.loc[earlier.group.eq(group), "mean_kw"]),
            atol=1e-4,
        )
    private_csv(p[["group", "chp", "mean_kw", "offset_mm"]].sort_values(["group", "mean_kw"]), NAME)
    N.save(fig, NAME, summary(p, "mean_kw"))
    print("largest sideways offset (mm):", round(float(p.offset_mm.abs().max()), 2))


if __name__ == "__main__":
    main()
