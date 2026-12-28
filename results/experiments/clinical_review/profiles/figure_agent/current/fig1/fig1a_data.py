"""Fig. 1a: the sites on a map of England, by service group, with the cohort as heading.

Requested by Nicolas on 22 December 2026 (replaces the symbol grid and text inventory; the
inputs move to b as labelled coverage lines).

- Heading: 84 meters at 77 clinical sites in 18 NHS trusts across six English regions
  (``profiles/cohort.json``, asserted).
- Map: the seven NHS England regions (ONS, January 2024; the sites lie in six), simplified as in
  Fig. 2b. Each site is one mark in the colour and shape of its service group
  (``_nature.GROUP3``/``GROUP3_MARKER``) at its postcode centroid rounded to the nearest 10 km on
  the British National Grid (the 48 positions of Fig. 2b). Sites sharing or crowding a position are
  pushed apart just enough not to overlap (deterministic), so a mark can sit up to a few
  kilometres from its rounded position. No coordinate or site attribute is exported.
- Key: the three groups with counts spelled out and examples from the recorded site use
  (other inpatient: 19 mental health, 4 community hospitals with beds, 3 other; other clinical:
  12 clinics or treatment centres, 15 general healthcare, 6 community clinics without beds,
  3 day hospitals, 4 other).
Credits for the caption: boundaries from the Office for National Statistics; contains OS data
(c) Crown copyright and database right.
"""

import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from _layout import HALF, LABEL, PROFILES, ROOT, TOP_H, F, N, canvas, figure, private_csv

NAME = "fig1a_data"
HEADING = "84 meters at 77 clinical sites in 18 NHS trusts\nacross six English regions"
GROUPS = [  # (roster group, _nature group, first line, second line)
    ("acute", "acute", "11 acute hospitals", None),
    (
        "other_inpatient",
        "other inpatient",
        "26 other inpatient sites",
        "(e.g. mental health,\ncommunity hospitals)",
    ),
    (
        "other_clinical",
        "other clinical",
        "40 other clinical sites",
        "(e.g. clinics, treatment\ncentres, day hospitals)",
    ),
]
MAP = dict(x=0.0, y=0.5, h=TOP_H - 9.0)  # map box (mm); width follows the aspect
XLIM = (70_000, 665_000)  # British National Grid metres, as in Fig. 2b
YLIM = (-12_000, 675_000)
MIN_GAP = 1.5  # minimum distance between mark centres (mm)


def sites():
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_profiles"))
    from estate import roster  # noqa: PLC0415

    r = roster().sort_values("j")
    pos = (
        pd.read_parquet(ROOT / "code/data/geo/sites_geo.parquet")
        .set_index("site_code")
        .reindex(r.index)
    )
    cell = pos[["eastings", "northings"]].div(10_000).round(0).mul(10_000)
    assert not cell.isna().any().any() and len(cell.drop_duplicates()) == 48
    out = pd.DataFrame(
        {"group": r.group.to_numpy(), "e": cell.eastings.to_numpy(), "n": cell.northings.to_numpy()}
    )
    assert out.group.value_counts().to_dict() == {
        "other_clinical": 40,
        "other_inpatient": 26,
        "acute": 11,
    }
    return out


def separate(xy, anchor, gap, steps=400, pull=0.04):
    """Push marks apart to at least ``gap`` (mm) while pulling each back towards its anchor."""
    xy = xy.copy()
    for _ in range(steps):
        d = xy[:, None, :] - xy[None, :, :]
        dist = np.hypot(d[..., 0], d[..., 1]) + np.eye(len(xy))
        over = np.clip(gap - dist, 0, None) * (1 - np.eye(len(xy)))
        if over.max() < 1e-3:
            break
        push = (d / dist[..., None] * over[..., None] / 2).sum(axis=1)
        xy += push + pull * (anchor - xy)
    return xy


def main():
    cohort = json.loads((PROFILES / "cohort.json").read_text())
    assert (cohort["meters"], cohort["sites"], cohort["trusts"], cohort["regions"]) == (
        84,
        77,
        18,
        6,
    )
    s = sites()
    regions = gpd.read_file(ROOT / "code/data/geo/nhs_regions_en.geojson").to_crs(27700)
    assert len(regions) == 7
    regions.geometry = regions.geometry.simplify(850)

    fig = figure(HALF, TOP_H)
    cv = canvas(fig)
    F.text(cv, 0, TOP_H - 0.3, HEADING, size=LABEL, va="top", linespacing=1.25)

    scale = (YLIM[1] - YLIM[0]) / MAP["h"]  # metres per mm
    width = (XLIM[1] - XLIM[0]) / scale
    ax = F.axes_mm(fig, MAP["x"], MAP["y"], width, MAP["h"])
    ax.axis("off")
    regions.plot(
        ax=ax, facecolor=N.MAP["land"], edgecolor=N.MAP["boundary"], linewidth=N.LW["axis"]
    )
    regions.dissolve().boundary.plot(ax=ax, color=N.MAP["coast"], linewidth=N.LW["reference"] * 0.5)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)

    # Order: acute first so they sit closest to their positions; then by position (deterministic).
    rank = {g: k for k, (g, *_) in enumerate(GROUPS)}
    s = (
        s.assign(rank=s.group.map(rank))
        .sort_values(["rank", "e", "n"], kind="stable")
        .reset_index(drop=True)
    )
    anchor = np.c_[(s.e - XLIM[0]) / scale, (s.n - YLIM[0]) / scale]
    rng = np.random.default_rng(7)
    start = anchor + rng.normal(0, 0.05, anchor.shape)  # break exact ties reproducibly
    xy = separate(start, anchor, MIN_GAP)
    shift = np.hypot(*(xy - anchor).T)
    for g, key, *_ in GROUPS:
        m = s.group.eq(g).to_numpy()
        marker = N.GROUP3_MARKER[key]
        ax.plot(XLIM[0] + xy[m, 0] * scale, YLIM[0] + xy[m, 1] * scale, ls="none", marker=marker,
                ms=F.marker_size(marker) * 0.72, color=N.GROUP3[key], mec="white", mew=0.25, zorder=3)  # fmt: skip

    # Key: symbol, count and examples.
    x0, y = width + 3.0, MAP["y"] + MAP["h"] * 0.74
    for _g, key, first, second in GROUPS:
        marker = N.GROUP3_MARKER[key]
        cv.plot(x0, y, ls="none", marker=marker, ms=F.marker_size(marker), color=N.GROUP3[key])
        F.text(cv, x0 + 2.2, y, first, size=LABEL, va="center")
        if second:
            F.text(cv, x0 + 2.2, y - 1.7, second, va="top", linespacing=1.2)
        y -= 4.4 + (2.6 * (second.count("\n") + 1) if second else 0)
    N.save(
        fig,
        NAME,
        credit="Boundaries: Office for National Statistics. Contains OS data (c) Crown copyright and database right.",
    )
    private_csv(pd.DataFrame({"group": s.group, "shift_mm": shift.round(2)}), NAME)
    print(f"marks moved from their rounded position: median {np.median(shift):.2f} mm, max {shift.max():.2f} mm "
          f"({shift.max() * scale / 1000:.0f} km)")  # fmt: skip


if __name__ == "__main__":
    main()
