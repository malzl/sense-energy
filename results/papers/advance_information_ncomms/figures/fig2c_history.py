"""Figure 2c: how much history the pretrained models need (lead 1).

Site-scaled WIS (%) at a one-day lead against the history the model reads at the issue, in
half-hours on a log axis: Chronos-3 Large at 672, 8,192 and 32,768 half-hours (2 weeks, about 24
weeks, 683 days; the history starts at the later of the limit and the site's first original
reading), Chronos-2 at 672 and 8,192 (its maximum) and Chronos-3 Base at 32,768, all without
covariates; points of one model are joined.

Two comparators are drawn as unjoined points at the history their inputs span (a model's score
drawn as a horizontal line is not one of the reference lines the specification allows: 0, 1 or a
nominal level): the weekly analogue (8 weeks = 2,688 half-hours) and the LightGBM with long-history
features (52 weeks = 17,472 half-hours; its holiday ratio can reach further back, and it was trained
on the pooled training period of all sites).

Missing forecasts: a history without a forecast file is not drawn; the data file marks it
(``drawn`` = False). Source: ``fig2_scores/summary.csv``.
"""

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator

LEAD = 1


def main():
    F.check_fresh()
    wis = F.score_grid("wis")[LEAD]
    rows = []
    for family, keys in F.CONTEXT_LINES.items():
        for key in keys:
            rows.append(
                dict(model=key, name=family, history=F.MODELS[key][3], wis=wis[key], joined=True)
            )
    for key, history in F.COMPARATOR_HISTORY.items():
        rows.append(dict(model=key, name=F.name(key), history=history, wis=wis[key], joined=False))
    data = pd.DataFrame(rows).assign(lead=LEAD)
    data["drawn"] = data.wis.notna()

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    family_of = {keys[-1]: family for family, keys in F.CONTEXT_LINES.items()}  # representative
    style = dict(ms=P.st.MARKER_SIZE, mec="white", mew=P.st.MARKER_EDGE, zorder=3)
    shown = []
    for key in F.MODEL_ORDER:  # fixed order; a family is drawn (and named) once
        if key in family_of:
            part = data[data.name.eq(family_of[key])]
            width = "primary" if key == F.REFERENCE else "secondary"
            kw = dict(lw=P.st.LINEWIDTH[width])
        elif key in F.COMPARATOR_HISTORY:
            part = data[data.model.eq(key)]
            kw = dict(ls="none")
        else:
            continue
        if not part.drawn.any():
            continue
        ax.plot(part.history, part.wis, color=F.color(key), marker=F.marker(key), **kw, **style)
        shown.append(key)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(F.CONTEXTS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{c:,}" for c in F.CONTEXTS])
    ax.set_xlim(F.CONTEXTS[0] / 1.5, F.CONTEXTS[-1] * 1.5)
    top = np.nanmax(data.wis.to_numpy(dtype=float))
    ax.set_ylim(0, 2.0 * np.ceil(1.05 * top / 2.0))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel("History read at the issue (half-hours)")
    ax.set_ylabel(F.WIS_LABEL)

    handles, labels = F.model_legend(shown)
    for handle, key in zip(handles, shown, strict=True):
        if key in F.COMPARATOR_HISTORY:
            handle.set_linestyle("none")
    # Two columns: with all five entries a third column would widen the panel beyond 3.5 in; the
    # third legend row then only extends the panel downwards (axes as in b).
    P.st.add_bottom_legend(
        ax, handles=handles, labels=labels, lowercase=False, ncol=2, anchor_y=-0.22, bottom=0.36
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig2c_history", data=data.round(4))
    print(data[["name", "history", "wis", "drawn"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
