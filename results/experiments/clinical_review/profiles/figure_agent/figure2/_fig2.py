"""Shared layout and data of the Figure 2 proof (page 5, ``fig:data``).

Brief: ``../README.md``, section "Figure 2". New order of the original panels:

    a  services and mean grid demand   (old b)     b  map of rounded site positions (old a)
    c  day-type profiles               (old d)     d  floor area and CHP status     (old c)
    e  agreed electrical capacity (optional, new)

Style: the draft's ``_nature`` and ``_descriptive`` from
``results/papers/clinical_forecasting/focused/figure_code``, imported read-only. ``N.OUT`` is
redirected to ``./out`` so nothing is written next to the original panels.

House rules (user, 2026-12-15): data, axes with units, plain legends, facet names and panel
letters only. Text in ink, two sizes (7 pt labels, 6.5 pt ticks and names). Every colour has a
second cue (the group shapes of ``_nature``).

Per-site data (``sites``) are joined in memory by roster position ``j`` and never written with
an identifier: mean grid demand and service class from the draft's ``_paper.v2_panel`` (the
original calculation of the old panels b and c, checked against their frozen data), floor area
and the three-state CHP field from ``estate_patterns.observed`` and agreed capacity from
``estate.load_eric`` (2023/24).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]  # repository root
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
PAPER = ROOT / "results/papers/advance_information_ncomms/figures"  # _paper.v2_panel
PROFILES_CODE = ROOT / "code/scripts/hospital_profiles"
for _p in (STYLE, ROOT / "code/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _descriptive as D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _descriptive import N  # noqa: E402

N.OUT = HERE / "out"  # keep the original panels untouched

# Wording of the brief: "grid demand" on axes.
LABELS = {
    "kw": "Mean grid demand (kW)",
    "pct": "Grid demand (% of weekday mean)",
    "floor": N.LABELS["floor_area"],
    "kva": "Agreed electrical capacity (kVA)",
    "day_blocks": N.LABELS["day_blocks"],
}
GROUP_NAME = {
    "acute": "Acute hospitals",
    "other inpatient": "Other inpatient sites",
    "other clinical": "Other clinical sites",
}
ROW_TOP = 66.0  # height of a and b (mm), as the original top row
ROW_BOTTOM = 58.0  # height of c (half), d and e (mm), as the original bottom row
LEFT_ROWS = 24.0  # left margin for the row names of a and e (mm)
TEXT = N.FONT["tick"]  # 6.5 pt names
LABEL = N.FONT["label"]  # 7 pt axis labels
CHP_STATES = ["Reported units", "Reported zero", "Unknown"]


def sites() -> pd.DataFrame:
    """One row per site in roster order ``j``: use, group, mean_kw, floor_m2, chp, capacity_kva.

    In memory only. Asserts the counts of the brief and that mean grid demand reproduces the
    frozen data of the original panels (fig1b_scale_data, fig1c_area_data) to their rounding.
    """
    for p in (PAPER, PROFILES_CODE):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import _paper as P  # noqa: PLC0415 (reconfigures matplotlib; restored below)
    from estate import load_eric, roster  # noqa: PLC0415
    from estate_patterns import observed  # noqa: PLC0415

    _, _, s = P.v2_panel()
    N.configure()
    r = roster().sort_values("j")
    assert (r.j.to_numpy() == np.arange(77)).all() and (s.j.to_numpy() == np.arange(77)).all()
    a = observed()  # roster order j, index = site code (dropped below)
    _, e = load_eric("2023_24", r)
    group = D.site_group(s.acute, s.inpatient)
    assert (pd.Series(group).str.replace(" ", "_").to_numpy() == a.group.to_numpy()).all()
    out = pd.DataFrame(
        {
            "use": s.use.to_numpy(),
            "group": group,
            "mean_kw": s.mean_kw.to_numpy(),
            "floor_m2": a.floor_m2.to_numpy(),
            "chp": a.chp.to_numpy(),
            "capacity_kva": e.capacity_kva.to_numpy(dtype=float),
            "eric_present": e.present.to_numpy(),
            "observed_kw": a.import_kw.to_numpy(),  # clock-change days left out
        }
    )
    # Counts of the brief.
    assert out.group.value_counts().to_dict() == {
        "other clinical": 40,
        "other inpatient": 26,
        "acute": 11,
    }
    assert out.use.value_counts().reindex(P.USE_CLASS_ORDER).tolist() == [11, 4, 19, 3, 40]
    f = out[out.floor_m2.notna()]
    assert len(f) == 62 and f.chp.value_counts().reindex(CHP_STATES).tolist() == [11, 46, 5]
    assert out.chp.eq("Unknown").sum() == 20
    # Mean grid demand reproduces the frozen data of the original panels.
    frozen = pd.read_csv(D.FROZEN / "fig1b_scale_data.csv")
    for use, part in out.groupby("use"):
        np.testing.assert_allclose(
            np.sort(part.mean_kw), np.sort(frozen.loc[frozen.use.eq(use), "mean_kw"]), rtol=2e-5
        )
    area = pd.read_csv(D.FROZEN / "fig1c_area_data.csv").sort_values(["floor", "mean_kw"])
    mine = f.sort_values(["floor_m2", "mean_kw"])
    np.testing.assert_allclose(mine.floor_m2, area.floor)
    np.testing.assert_allclose(mine.mean_kw, area.mean_kw, rtol=2e-5, atol=6e-5)
    return out


def capacity(s: pd.DataFrame) -> pd.DataFrame:
    """Sites with positive agreed capacity in 2023/24 and the checks of the brief."""
    c = s[s.capacity_kva.gt(0)]
    assert len(c) == 51
    assert c.group.value_counts().reindex(N.GROUP3_ORDER).tolist() == [11, 19, 21]
    assert (c.capacity_kva.min(), c.capacity_kva.max(), c.capacity_kva.median()) == (
        40.0,
        8000.0,
        210.0,
    )
    assert c.floor_m2.notna().all()
    excluded = s[~s.capacity_kva.gt(0)]
    assert len(excluded) == 26 and excluded.capacity_kva.eq(0).sum() == 10
    assert (excluded.eric_present & excluded.capacity_kva.isna()).sum() == 1  # not applicable
    assert (~excluded.eric_present).sum() == 15
    return c


def lanes(x_mm: np.ndarray, diameter: float, gap: float = 0.25) -> np.ndarray:
    """Vertical lane of each point (0, -1, +1, -2, ...) so that no two points in a lane overlap
    (the rule of the original panel b, at print size)."""
    order = np.argsort(x_mm, kind="stable")
    lane = np.zeros(len(x_mm), dtype=int)
    placed: dict[int, list[float]] = {}
    for i in order:
        for k in (0, -1, 1, -2, 2, -3, 3):
            if all(abs(x_mm[i] - x) >= diameter + gap for x in placed.get(k, [])):
                lane[i] = k
                placed.setdefault(k, []).append(x_mm[i])
                break
        else:  # pragma: no cover
            raise RuntimeError("no free lane")
    return lane


def group_mark(ax, x, y, group, transform, size=None):
    """The group symbol (colour and shape) at (x, y) in ``transform`` coordinates."""
    m = N.GROUP3_MARKER[group]
    ax.plot(
        x,
        y,
        marker=m,
        ms=(size or N.MARKER) * N.MARKER_SCALE[m],
        color=N.GROUP3[group],
        mec="none",
        ls="none",
        transform=transform,
        clip_on=False,
    )
