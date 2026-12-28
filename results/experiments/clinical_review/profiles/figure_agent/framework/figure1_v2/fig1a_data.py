"""Fig. 1a: the sites and the data linked to them.

Top: one symbol per clinical site in the colours and shapes of the three service groups
(``_nature.GROUP3``/``GROUP3_MARKER``, carried through Fig. 2): 11 acute hospitals, 26 other
inpatient sites, 40 other clinical sites; 84 meters at 77 sites in 18 NHS trusts across six
regions of England (``profiles/cohort.json``, asserted). The meter and site counts have different
denominators; a half-hourly site total sums the retained meters at that site.

Below: the short inventory, two lines per source (name at 7 pt, detail at 6.5 pt), the brief's
proposed copy. Its rows share ``ROW_Y`` with the coverage bars of b. Secondary records (hospital
activity, air quality) are left out for space; candidate sources are not the tested inputs (d).
"""

import json
import math

import pandas as pd
from _layout import HALF, LABEL, PROFILES, ROW_Y, SOURCES, TOP_H, F, N, canvas, figure

NAME = "fig1a_data"
GROUPS = [("acute", "acute", "acute"), ("other inpatient", "other_inpatient", "other inpatient")]
GROUPS += [("other clinical", "other_clinical", "other clinical")]
PER_ROW = 20
PITCH = 2.4  # symbol spacing (mm)
GROUP_GAP = 0.9
X0 = F.GRID_X
LINE_GAP = 1.25  # half the distance between the two lines of an inventory row (mm)


def main():
    cohort = json.loads((PROFILES / "cohort.json").read_text())
    assert (cohort["meters"], cohort["sites"], cohort["trusts"], cohort["regions"]) == (
        84,
        77,
        18,
        6,
    )
    counts = {key: cohort["clinical_groups"][key] for _, key, _ in GROUPS}
    assert list(counts.values()) == [11, 26, 40]

    fig = figure(HALF, TOP_H)
    ax = canvas(fig)
    heading = "84 meters at 77 clinical sites in 18 NHS trusts\nacross six English regions"
    F.text(ax, 0, TOP_H - 0.3, heading, size=LABEL, va="top", linespacing=1.25)

    rows = []
    y = TOP_H - 9.0
    for group, key, words in GROUPS:
        n = counts[key]
        lines = math.ceil(n / PER_ROW)
        marker = N.GROUP3_MARKER[group]
        for k in range(n):
            r, c = divmod(k, PER_ROW)
            x, yy = X0 + PITCH / 2 + c * PITCH, y - r * PITCH
            ax.plot(x, yy, marker=marker, ms=F.marker_size(marker) * 0.92, color=N.GROUP3[group],
                    mec="none", ls="none", clip_on=False)  # fmt: skip
            rows.append(
                dict(part="sites", group=group, symbol=k + 1, x_mm=round(x, 2), y_mm=round(yy, 2))
            )
        F.text(ax, X0 - 0.6, y - (lines - 1) * PITCH / 2, f"{n} {words}", ha="right", va="center")
        y -= lines * PITCH + GROUP_GAP
    last = y + GROUP_GAP + PITCH  # centre of the lowest row of symbols
    assert last - 1.0 > ROW_Y[0] + LINE_GAP + 1.2, "symbols run into the inventory"

    for (label, detail), yy in zip(SOURCES, ROW_Y, strict=True):
        F.text(ax, 0, yy + LINE_GAP, label, size=LABEL, va="center")
        F.text(ax, 0, yy - LINE_GAP, detail, va="center")
        rows.append(dict(part="inventory", group=label, symbol=None, x_mm=0.0, y_mm=round(yy, 2)))
    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
