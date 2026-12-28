"""Reproduce the additional appendix tables from the aggregate scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from refit_tables import fmt as f


def extra(root, table, row):
    def get(label):
        return pd.read_csv(Path(root) / (label + ".csv"))

    grid, ref, common, varying = map(get, ["mix", "refits", "common", "vary"])
    assert len(grid) == 50 and len(varying) == 48 and len(common) == 144
    assert (get("replay").max_error == 0).all()
    np.testing.assert_allclose(grid.withheld - grid.reused, grid.distortion)
    np.testing.assert_allclose(grid.balanced - grid.predicted, grid["shift"])
    np.testing.assert_allclose(grid.distortion - grid["shift"], grid.error)
    np.testing.assert_allclose(grid.score_shift, (grid.share / 50 - 1) * grid.g)
    alt = get("transport")
    assert len(alt) == 12 and (alt.predicted * alt.observed > 0).all()
    assert (abs(alt["shift"]) < abs(alt.change)).all()

    def interval(r, key):
        return "[" + f(getattr(r, key + "14_lo")) + ", " + f(getattr(r, key + "14_hi")) + "]"

    comparisons, dates, scales, vary = "", "", "", ""
    for src, name in [("sense", "SENSE"), ("uci", "Portugal")]:
        if src == "uci":
            comparisons += r"\midrule" + "\n"
            vary += r"\midrule" + "\n"
        for r in grid.query("epoch==16 and data==@src").sort_values("share").itertuples():
            if r.share == 90:
                rr = ref.query("data==@src and fold==0").iloc[0]
                np.testing.assert_allclose(
                    [r.reused, r.withheld, r.distortion],
                    [rr.reused, rr.unseen, rr["shift"]],
                    atol=1.0e-5,
                )
            comparisons += row(
                name if r.share == 10 else "",
                int(r.share),
                f(r.predicted),
                f(r.reused),
                f(r.withheld),
                f(r.shift),
                f(r.distortion),
                interval(r, "distortion"),
                f(r.change),
            )
        for mode, desc in [("fixed", "Fixed"), ("variable", "Varied")]:
            for n in (1, 2):
                v = varying.query(
                    "subset=='assigned' and data==@src and regime==@mode and epoch==@n"
                )
                assert len(v) == 3
                vary += row(
                    name if mode == "fixed" and n == 1 else "",
                    desc if n == 1 else "",
                    n,
                    f(v.recovered.mean()),
                    "[" + f(v.recovered.min()) + ", " + f(v.recovered.max()) + "]",
                    f(v.advantage.mean()),
                    int((v.maximum > v.threshold).sum()),
                )
    assert not (varying.query("subset=='withheld'").cert > 0).any()
    assert (varying.query("regime=='variable'").cert == 0).all()
    for e, v in grid.query("share!=50").groupby("epoch"):
        assert len(v) == 8
        dates += row(
            e,
            int((v["shift"] * v.distortion > 0).sum()),
            int((v.reused * v.predicted > 0).sum()),
            *[
                f(abs(t).mean())
                for t in (
                    v.distortion,
                    v.distortion - v.linear,
                    v.error,
                    v.change_error,
                    v.reused_error,
                )
            ],
        )
    for src, name in [("sense", "SENSE"), ("uci", "Portugal"), ("noaa", "Temperature")]:
        if src != "sense":
            scales += r"\midrule" + "\n"
        for model in ["tiny", "mini"]:
            h = common.query(
                "data==@src and model==@model and epoch==16 and subset=='train'"
            ).set_index(["design", "scaling"])
            scales += row(
                name if model == "tiny" else "",
                model.capitalize(),
                *[
                    f(h.loc[(task, s), col], 1)
                    for task in ("history", "issue")
                    for col in ("advantage", "rate")
                    for s in ("individual", "common")
                ],
            )
    return dict(
        mix=table(
            r"\textbf{The gap changed sign as the share of early forecasts increased.} Share gives the percentage of forecasts issued at 16:30 during fine-tuning. One fit with equal shares predicted the reduction in CRPS on training dates ($V^*$) and the gap ($P$). We measured the reduction on training dates ($V_r$) and the same dates held out ($V_w$). Reductions are percentages. We report the measured gap $\Gamma=V_w-V_r$, the predicted gap, the interval and the change from equal shares in percentage points.",
            "mix",
            "lrrrrrrrr",
            [
                "Dataset",
                r"Share (\%)",
                r"$V^*$",
                r"$V_r$",
                r"$V_w$",
                r"$P$",
                r"$\Gamma$",
                "95\\% interval",
                r"$\Gamma-\Gamma(1/2)$",
            ],
            comparisons,
        ),
        budgets=table(
            r"\textbf{After 16 epochs, one fit per dataset predicted the preferred issue time on training dates in all eight comparisons with unequal shares.} The first two counts give correct predictions of the sign of $\Gamma$ and the ranking on training dates. We compared three predictions for $\Gamma$ (zero, a linear approximation and $P$). The last two errors compare $P$ with the change in $\Gamma$ from equal shares and $V^*$ with $V_r$.",
            "budgets",
            "rrrrrrrr",
            [
                "",
                r"\multicolumn{2}{c}{Correct out of eight}",
                r"\multicolumn{5}{c}{Mean absolute error (percentage points)}",
            ],
            dates,
            [
                "Epochs",
                "Gap sign",
                "Ranking",
                "Zero",
                "Linear",
                r"$P$",
                r"$\Delta\Gamma$",
                r"$V^*$",
            ],
        ),
        varying=table(
            r"\textbf{After two epochs, fewer pairs favoured the assigned time range when inputs varied.} Nine of every ten examples came from earlier dates. We compared 16:30 and midnight on the remaining dates. The mean and range give the percentage of pairs favouring the assigned setting across three random assignments. Gain measures the percentage reduction in CRPS relative to an independent assignment. The last column counts fits with a positive lower bound.",
            "short",
            "llrrrrr",
            ["Dataset", "Inputs", "Epochs", r"Mean (\%)", r"Range (\%)", r"Gain (\%)", r"$R_c>0$"],
            vary,
        ),
        scale=table(
            r"\textbf{The preference for the trained setting persisted with a common loss weight for each date.} We compared separate weights for each setting with a common weight. Gain gives the percentage reduction in CRPS relative to an independent assignment. The columns labelled Pairs give the percentage of pairs favouring the trained setting.",
            "scalecheck",
            "llrrrrrrrr",
            [
                "Dataset",
                "Model",
                r"\multicolumn{2}{c}{History gain}",
                r"\multicolumn{2}{c}{Pairs}",
                r"\multicolumn{2}{c}{Issue time gain}",
                r"\multicolumn{2}{c}{Pairs}",
            ],
            scales,
            ["", ""] + ["Separate", "Common"] * 4,
        ),
    )
