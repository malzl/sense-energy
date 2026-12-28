"""Figure 5 layout and data (brief ``../README.md``, "Figure 5"); shared code in ``../_current_fig45.py``.

    a  CRPS in kW against floor area | b  normalised CRPS against floor area    two 81 x 56 mm
    c  CRPS by target weekday, three service groups, bank holidays apart       168 x 47 mm
    d  sites with the lowest CRPS by method and lead day (optional strip)      168 x 30 mm

a-c: the history-only Chronos-3 Large forecast of Fig. 4, first 24 elapsed hours (leads 0.5-24 h)
of every daily 16:30 issue. Site marks reuse Figure 2d's drawing code (``figure2/fig2d_area.py``:
dark ring around a filled service symbol = reported CHP units, plain filled = reported zero,
open = unknown), imported without writing bytecode there.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
sys.path.insert(1, str(HERE.parents[1] / "figure2"))

import fig2d_area as F2  # noqa: E402  (Figure 2d marks; sets N.OUT, reset below)
from _current_fig45 import (  # noqa: E402,F401
    FULL,
    HALF,
    LABEL,
    MEAN_DEMAND,
    METHOD_NAMES,
    TEXT,
    D,
    F,
    N,
    axes_mm,
    cadence,
    close,
    data_dir,
    figure,
    np,
    pd,
    private_dir,
    read,
    use_out,
)

use_out(HERE)
PRIVATE = HERE / "private"  # per-site plot data, never public
GROUP = {"acute": "acute", "other_inpatient": "other inpatient", "other_clinical": "other clinical"}
GROUP_NAME = {
    "acute": "Acute hospitals",
    "other inpatient": "Other inpatient sites",
    "other clinical": "Other clinical sites",
}
CHP_STATES = F2.CHP_STATES


def first_day_mean(cad: str) -> float:
    """77-site mean CRPS of Chronos-3 Large on day 1 (Fig. 4a), the reference in c."""
    s = read(data_dir(cad) / "fig4abc_scores.csv", cad)
    return float(s.loc[(s.method == "large") & (s.lead_window == "day_1"), "crps_pct"].iloc[0])
