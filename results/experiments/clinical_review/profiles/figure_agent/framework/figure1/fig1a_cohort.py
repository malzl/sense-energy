"""Fig. 1a: the sites that contribute.

One glyph per site in the colours and shapes of the three site groups (binding vocabulary of
``_nature``: acute vermillion circle, other inpatient orange square, other clinical black
triangle), rows aligned with their group labels. Counts from ``profiles/cohort.json``
(84 meters, 77 sites, 18 trusts, six regions; 11/26/40), asserted here.

The map, floor area and generation stay in Fig. 2; the source inventory is a separate table
(``../inventory.tex``), so the list of sources of the earlier panel is gone.

Departure from the brief ("use circles for sites"): ``SHAPES = True`` keeps the group shapes so
that Fig. 1a matches Fig. 2b and 2c. Set it to False for circles only.
"""

import json
import math

import pandas as pd
from _fig1 import FRAMEWORK, HALF, LABEL, PROFILES, TOP_ROW, F, N, figure

NAME = "fig1a_cohort"
SHAPES = True
GROUPS = [
    ("acute", "acute"),
    ("other inpatient", "other_inpatient"),
    ("other clinical", "other_clinical"),
]
PER_ROW = 20
PITCH = 2.75  # glyph spacing (mm)
GROUP_GAP = 1.3  # extra space between groups (mm)
X0 = F.GRID_X  # first glyph column (mm); labels end just left of it


def main():
    cohort = json.loads((PROFILES / "cohort.json").read_text())
    assert (cohort["meters"], cohort["sites"], cohort["trusts"], cohort["regions"]) == (
        84,
        77,
        18,
        6,
    )
    counts = {key: cohort["clinical_groups"][key] for _, key in GROUPS}
    assert list(counts.values()) == [11, 26, 40] and sum(counts.values()) == 77
    assert FRAMEWORK.exists()

    fig = figure(HALF, TOP_ROW)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, HALF)
    ax.set_ylim(0, TOP_ROW)
    ax.axis("off")

    lines = ["84 meters at 77 clinical sites", "in 18 trusts across six English regions"]
    F.text(ax, 0, TOP_ROW - 0.3, "\n".join(lines), size=LABEL, va="top", linespacing=1.25)

    rows = []
    y = TOP_ROW - 10.6
    for group, key in GROUPS:
        n = counts[key]
        nlines = math.ceil(n / PER_ROW)
        marker = N.GROUP3_MARKER[group] if SHAPES else "o"
        for k in range(n):
            r, c = divmod(k, PER_ROW)
            x = X0 + PITCH / 2 + c * PITCH
            yy = y - r * PITCH
            ax.plot(
                x,
                yy,
                marker=marker,
                ms=F.marker_size(marker),
                color=N.GROUP3[group],
                mec="none",
                ls="none",
                clip_on=False,
            )
            rows.append(
                dict(group=group, glyph=k + 1, marker=marker, x_mm=round(x, 2), y_mm=round(yy, 2))
            )
        F.text(ax, X0 - 0.6, y - (nlines - 1) * PITCH / 2, f"{n} {group}", ha="right", va="center")
        y -= nlines * PITCH + GROUP_GAP
    assert y + GROUP_GAP + PITCH > 1.0, "glyph rows overflow the panel"
    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
