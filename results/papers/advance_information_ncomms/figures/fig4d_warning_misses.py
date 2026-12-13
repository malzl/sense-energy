"""Figure 4d: at the matched warning rate, Chronos-3 Large with the calendar misses the fewest events.

Same warning as panel c (warning.py). Each model warns on its 2,260 site-days with the highest
forecast probability of the event (the matched warning rate, 9.6% of the 23,467 site-days, equal
to the event rate; ties in probability are broken by the forecast median of the daily maximum
relative to the site's threshold). Point: share of events missed by Chronos-3 Large with the
calendar minus the share missed by the model of the row (percentage points of the 2,260 events);
negative = Chronos-3 Large with the calendar misses fewer events. Error bars: 95% percentile
intervals from warning.py's bootstrap over 14-day blocks of target days (3,999 draws, seed 413),
sign-flipped with the difference. Rows top to bottom in the fixed model order (simple to complex).

Sign convention: the reference model with calendar minus the other model, so that the row of
Chronos-3 Large with history only is "calendar minus history only", as in Figure 3 and panel a
(summary.json stores model minus reference; both are in the data file).

Climatology is not drawn: its difference (about 40 points) would compress the other rows into a
few percent of the axis; its value and interval are in the data file (``drawn`` = False) and the
caption. A model absent from summary.json (no one-day forecast file yet) is listed likewise.
Source: ``P.V2/warning/summary.json``.
"""

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd

NOT_DRAWN = {"climatology": "off scale; value in caption"}


def rows() -> pd.DataFrame:
    summary = F.warning_summary()
    models = summary["models"]
    ref = models[F.REFERENCE]["missed_at_matched_rate"]
    out = []
    for key in F.WARNING_ORDER:
        if key == F.REFERENCE:
            continue
        m = models.get(key)
        base = dict(model=key, name=F.wname(key))
        if m is None:
            out.append(dict(base, drawn=False, reason="no one-day forecast file yet"))
            continue
        out.append(
            dict(
                base,
                missed_pct=100.0 * m["missed_at_matched_rate"],
                reference_missed_pct=100.0 * ref,
                model_minus_reference=100.0 * m["missed_minus_flag"],
                model_minus_reference_lo=100.0 * m["missed_minus_flag_lo"],
                model_minus_reference_hi=100.0 * m["missed_minus_flag_hi"],
                estimate=-100.0 * m["missed_minus_flag"],
                lo=-100.0 * m["missed_minus_flag_hi"],
                hi=-100.0 * m["missed_minus_flag_lo"],
                brier=m["brier"],
                drawn=key not in NOT_DRAWN,
                reason=NOT_DRAWN.get(key, ""),
            )
        )
    d = pd.DataFrame(out)
    d["events"] = summary["events"]
    d["site_days"] = summary["site_days"]
    d["interval"] = "14-day block bootstrap over target days, 3,999 draws, 95% percentile"
    return d


def main():
    data = rows()
    shown = data[data.drawn].reset_index(drop=True)
    assert np.allclose(
        shown.estimate.round(10), (shown.reference_missed_pct - shown.missed_pct).round(10)
    )

    fig, ax = P.st.figure(P.st.SQUARE)
    size = P.st.MARKER_SIZE
    for i, r in shown.iterrows():
        colour = F.wcolor(r.model)
        ax.errorbar(
            r.estimate,
            i,
            xerr=[[r.estimate - r.lo], [r.hi - r.estimate]],
            fmt=F.wmarker(r.model),
            ms=size,
            mfc=colour,
            mec="white",
            mew=P.st.MARKER_EDGE,
            ecolor=colour,
            elinewidth=P.st.LINEWIDTH["secondary"],
            capsize=0,
            zorder=3,
        )
    P.st.reference_line(ax, 0.0, axis="x")
    ax.set_yticks(range(len(shown)), [F.WARNING_LEGEND[k] for k in shown.model])
    ax.set_ylim(len(shown) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    lo = 5.0 * np.floor(shown.lo.min() / 5.0)
    ax.set_xlim(lo - 1.0, 2.0)
    ax.set_xticks(np.arange(lo, 0.1, 5.0))
    ax.grid(True, axis="x", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel("Chronos-3 Large with calendar minus model,\nevents missed (percentage points)")
    fig.subplots_adjust(left=0.38, right=0.96, top=0.975, bottom=0.36)
    F.pin_width(fig)
    P.save(fig, "fig4d_warning_misses", data=data.round(4))
    cols = ["name", "missed_pct", "estimate", "lo", "hi", "drawn"]
    print(data[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
