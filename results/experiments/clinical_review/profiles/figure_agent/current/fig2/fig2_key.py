"""Common key of Fig. 2b-d (168 mm, no panel letter): site type and CHP state.

Row 1: the three site groups (colour and shape). Row 2: the three CHP states, each shown with the
three group symbols in that state (ring = CHP units reported in ERIC 2023/24, filled = zero
reported, open = unknown), as in the earlier panel d. Plain legend, ink text.
"""

import matplotlib.pyplot as plt
import pandas as pd
from _fig2_shared import CHP_NAMES, CHP_STATES, FULL, GROUP_NAME, KEY_HEIGHT, N, handle
from matplotlib.legend_handler import HandlerTuple

NAME = "fig2_key"


def main():
    w, h = FULL, KEY_HEIGHT
    fig = plt.figure(figsize=(w * N.MM, h * N.MM))
    fig._nature_size = (w, h)
    kw = dict(
        frameon=False,
        handletextpad=0.5,
        columnspacing=2.0,
        borderaxespad=0.0,
        borderpad=0.0,
        bbox_transform=fig.transFigure,
        fontsize=N.FONT["legend"],
    )
    groups = [handle(g, "Reported zero") for g in N.GROUP3_ORDER]
    fig.legend(
        groups,
        [GROUP_NAME[g] for g in N.GROUP3_ORDER],
        loc="center",
        bbox_to_anchor=(0.5, (h - 2.4) / h),
        ncol=3,
        handlelength=1.0,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        **kw,
    )
    # Rings first, then the symbols: HandlerTuple(ndivide=3) places part i at slot i % 3, so this
    # keeps every entry in the order acute, other inpatient, other clinical.
    states = []
    for st in CHP_STATES:
        parts = [handle(g, st) for g in N.GROUP3_ORDER]
        states.append(tuple(q[0] for q in parts if len(q) == 2) + tuple(q[-1] for q in parts))
    fig.legend(
        states,
        [CHP_NAMES[st] for st in CHP_STATES],
        loc="center",
        bbox_to_anchor=(0.5, 2.4 / h),
        ncol=3,
        handlelength=3.2,
        handler_map={tuple: HandlerTuple(ndivide=3, pad=0.0)},
        **kw,
    )
    rows = [("site type", GROUP_NAME[g]) for g in N.GROUP3_ORDER]
    rows += [("CHP state", CHP_NAMES[st]) for st in CHP_STATES]
    N.save(fig, NAME, pd.DataFrame(rows, columns=["key", "entry"]))


if __name__ == "__main__":
    main()
