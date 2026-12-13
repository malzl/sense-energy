import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd
from common_paper import save
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator

LEAD = 1


def main():

    crps = F.score_grid("crps")[LEAD]
    rows = []
    for family, keys in F.CONTEXT_LINES.items():
        for key in keys:
            rows.append(
                dict(model=key, name=family, history=F.MODELS[key][3], crps=crps[key], joined=True)
            )
    for key, history in F.COMPARATOR_HISTORY.items():
        rows.append(
            dict(model=key, name=F.name(key), history=history, crps=crps[key], joined=False)
        )
    data = pd.DataFrame(rows).assign(lead=LEAD)
    data["drawn"] = data.crps.notna()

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
        ax.plot(part.history, part.crps, color=F.color(key), marker=F.marker(key), **kw, **style)
        shown.append(key)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(F.CONTEXTS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{c:,}" for c in F.CONTEXTS])
    ax.set_xlim(F.CONTEXTS[0] / 1.5, F.CONTEXTS[-1] * 1.5)
    top = np.nanmax(data.crps.to_numpy(dtype=float))
    ax.set_ylim(0, 2.0 * np.ceil(1.05 * top / 2.0))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel("Meter history (half-hours)")
    ax.set_ylabel("CRPS (% of mean import)")

    handles, labels = F.model_legend(shown)
    labels = [
        s.replace("weekly analogue", "weighted mean\nover eight weeks")
        .replace("long-history features", "52 weeks")
        .replace("with holiday class", "holidays as Sundays")
        for s in labels
    ]
    for handle, key in zip(handles, shown, strict=True):
        if key in F.COMPARATOR_HISTORY:
            handle.set_linestyle("none")
    # Two columns: with all five entries a third column would widen the panel beyond 3.5 in; the
    # third legend row then only extends the panel downwards (axes as in b).
    P.st.add_bottom_legend(
        ax, handles=handles, labels=labels, lowercase=False, ncol=2, anchor_y=-0.22, bottom=0.36
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    save(fig, "fig2c_history", data=data.round(4))
    print(data[["name", "history", "crps", "drawn"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
