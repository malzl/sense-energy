"""Fig. 4b: length of meter history and model size, one and seven days ahead.

At each target day, the distribution across the 77 sites of the paired difference in CRPS
"comparator minus Chronos-3 Large with 32,768 half-hours" (percentage points; positive favours the
longer history), for Chronos-3 Large with 672 and 8,192 half-hours and Chronos-3 Base with
32,768 half-hours (about 2, 24 and 97 weeks). The zero line is Chronos-3 Large with 32,768
half-hours (foundation blue). Violins, points and median ticks show sites; the white diamond and
black bar the equal-site mean and its paired 95 % interval (3,999 resamples of common 14-day
blocks). The original panel's design (draft Fig. 4c) restricted to the two days the brief names.

History supplied (``fig4_scores.history``, written to ``out/fig4b_history_check.csv``): at every
test issue at all 77 sites the history reached the cap (672, 8,192 or 32,768 half-hours), so the
caps are the actual lengths; the share of gap-filled half-hours in that history is reported there.
"""

import _fig4 as F4
import numpy as np
import pandas as pd
from _fig4 import B, N

NAME = "fig4b_history"
LEADS = (1, 7)


def main():
    import fig4_scores

    out = {}
    history = fig4_scores.history(out)
    assert history.cases_at_cap_pct.eq(100).all() and history.sites_always_at_cap.eq(77).all()

    fig, ax = F4.row_panel()
    N.style_axis(ax, grid="y")
    ax.axhline(0.0, **B.REFERENCE_MODEL_LINE)
    rows = []
    for i, lead in enumerate(LEADS):
        for k, key in enumerate(F4.B_MODELS):
            s, site = F4.paired(lead, key, F4.REFERENCE)
            assert s["draws"] == F4.DRAWS and s["sites"] == 77
            v = site.change.to_numpy()
            assert F4.DIFF_LIMITS[0] < v.min() and v.max() < F4.DIFF_LIMITS[1]
            pos = i + (k - 1) * B.SLOT
            N.distribution(
                ax, pos, B.transform(v), F4.COLOUR[key], width=B.VIOLIN, mean=float(B.transform(s["mean"])),
                ci=tuple(B.transform([s["lo"], s["hi"]])), point_size=B.POINT, seed=100 * lead + k,
            )  # fmt: skip
            common = dict(
                lead=lead,
                model=key,
                name=F4.NAME[key],
                reference="Chronos-3 Large, 32,768 half-hours",
            )
            rows.append(dict(common, statistic="mean", rank=np.nan, change=s["mean"], lo=s["lo"], hi=s["hi"],
                             sites_reference_better=s["sites_b_better"], sites=s["sites"], draws=s["draws"],
                             blocks=s["blocks"]))  # fmt: skip
            rows.append(dict(common, statistic="median", rank=np.nan, change=float(np.median(v))))
            rows.extend(
                dict(common, statistic="site", rank=r + 1, change=x)
                for r, x in enumerate(np.sort(v))
            )
    ax.set_xticks(range(len(LEADS)), [str(x) for x in LEADS])
    ax.set_xlim(-0.55, len(LEADS) - 0.45)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Target day after issue")
    F4.diff_axis(ax)
    handles = [B.model_handle(k) for k in F4.B_MODELS] + [B.reference_handle()]
    labels = [F4.NAME[k] for k in F4.B_MODELS] + ["Chronos-3 Large, 32,768 half-hours"]
    B.key(fig, handles, labels, "left")
    F4.fits(fig, fig.legends[0])
    data = pd.DataFrame(rows)
    ints = ["rank", "sites_reference_better", "sites", "draws", "blocks"]
    data[ints] = data[ints].astype("Int64")
    data["y_drawn"] = B.transform(data.change)
    F4.save(fig, NAME, data)
    history.to_csv(N.OUT / "fig4b_history_check.csv", index=False)
    print(
        data[data.statistic.eq("mean")][
            ["lead", "name", "change", "lo", "hi", "sites_reference_better"]
        ].round(3)
    )


if __name__ == "__main__":
    main()
