"""Replot only Fig. 3c in the revision, counting exposed half-hours even on the issue day."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "advance_information_ncomms"
REV = HERE.parent / "advance_information_revision"
sys.path.insert(0, str(PAPER / "figures"))
sys.path.insert(0, str(HERE.parents[2] / "code/scripts/hospital_forecast_v2"))
from event_scores import case_losses, events, forecasts, load_panel  # noqa: E402
from fig3c_labelled_examples import ARMS, F, P, label  # noqa: E402
from holiday import score  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def estimates():
    a, r = load_panel()
    ev = events()
    c = ev[(ev.group == "holiday") & (ev.observed > 0)].copy()
    n = np.r_[0, np.cumsum(a["holiday"].astype(int))]
    rows = []
    for arm in ARMS:
        fam, ctx, cal = arm.split("_")
        limit = 672 if cal == "flag14" else int(ctx[1:])
        end = c["last"].to_numpy() + 1
        counts = n[end] - n[end - np.minimum(limit, c.history.to_numpy())]
        w = []
        for name in (arm, f"{fam}_{ctx}_none"):
            w.append(case_losses(forecasts(name)[c.index], c, a, r).wis.to_numpy())
        c["v"] = w[0] - w[1]
        for group, sel in enumerate([counts == 0, counts > 0]):
            rows.append(dict(arm=arm, any_prior=group, **score(c[sel])))
    return pd.DataFrame(rows)


def main():
    data = estimates()
    data.to_csv(HERE / "flag_exposure.csv", index=False)
    fig, ax = P.st.figure(P.st.SQUARE)
    colors = [P.VIEW_COLORS[x] for x in ("0", ">=1")]
    for r in data.itertuples():
        if r.dates < 3:
            continue
        ax.errorbar(
            r.mean,
            ARMS.index(r.arm) + (-0.17 if not r.any_prior else 0.17),
            xerr=[[r.mean - r.low], [r.high - r.mean]],
            fmt="o",
            ms=P.st.MARKER_SIZE,
            mfc=colors[r.any_prior],
            mec="white",
            mew=0.4,
            ecolor=colors[r.any_prior],
            elinewidth=P.st.LINEWIDTH["secondary"],
            capsize=0,
        )
    P.st.reference_line(ax, 0.0, axis="x")
    ax.set_yticks(range(len(ARMS)), [label(arm) for arm in ARMS])
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-12, 39)
    ax.set_xticks(np.arange(-10, 36, 10))
    ax.grid(True, axis="x", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel(F.CHANGE_LABEL)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=P.st.MARKER_SIZE, mfc=x, mec="white")
        for x in colors
    ]
    legend = P.st.add_bottom_legend(
        ax, handles=handles, labels=["no prior holiday label", "prior holiday label"], bottom=0.24
    )
    fig.subplots_adjust(left=0.36, right=0.97, top=0.975)
    F.centre_legend(fig, ax, legend)
    F.pin_width(fig)
    path = REV / "figures/fig3c_labelled_examples.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    print(data.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
