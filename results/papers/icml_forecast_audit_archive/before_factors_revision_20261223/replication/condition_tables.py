"""Assemble the comparison of individual scores, window sampling and model sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd
from refit_tables import fmt as f
from refit_tables import iv


def conditions(root, table, row):
    def get(label):
        return pd.read_csv(Path(root) / (label + ".csv"))

    v = get("modern")
    b = get("vary_fold")
    groups = get("site_counts")
    assert len(b) == 100 and len(v) == 60 and len(groups) == 4
    assert (groups.understates + groups.overstates == groups.series).all() and (
        groups.ties == 0
    ).all()
    assert not v.duplicated(["data", "model", "share", "rate", "epoch"]).any()
    assert (abs(v.reused + v.distortion - v.withheld) < 1.0e-9).all()
    np.testing.assert_allclose(v.withheld, 100 * (1 - v.midnight / v.early), atol=1.0e-10)
    std = ""
    repeat = ""
    mod = ""
    for src, label in [("sense", "SENSE"), ("uci", "Portugal")]:
        if src == "uci":
            std += "\\midrule\n"
            repeat += "\\midrule\n"
            mod += "\\midrule\n"
        x = v.query("data==@src and model=='bolt'")
        z = x.query("epoch==0 and share==70").iloc[0]
        std += row(
            label,
            "--",
            "0",
            f(z.early, 2),
            f(z.midnight, 2),
            f(z.reused),
            f(z.withheld),
            "--",
            "--",
        )
        for share in (70, 90):
            for r in (
                x.query("share==@share and epoch in [1,4,16]").sort_values("epoch").itertuples()
            ):
                std += row(
                    "",
                    share if r.epoch == 1 else "",
                    r.epoch,
                    f(r.early, 2),
                    f(r.midnight, 2),
                    f(r.reused),
                    f(r.withheld),
                    f(r.distortion),
                    iv(r.distortion_lo, r.distortion_hi),
                )
        for mode, desc in [
            ("undiluted", "Fixed inputs"),
            ("variable_alone", "Varied inputs"),
            ("fixed", "Fixed inputs plus earlier dates"),
            ("variable", "Varied inputs plus earlier dates"),
        ]:
            sub = b.query("data==@src and regime==@mode").set_index("epoch")
            assert set(sub.index) == {1, 2, 4, 8, 16}
            r = sub.loc[16]
            repeat += row(
                label if mode == "undiluted" else "",
                desc,
                *[f(sub.loc[i, "distortion"]) for i in (1, 2, 4, 8, 16)],
                iv(r.distortion14_lo, r.distortion14_hi),
                iv(r.distortion28_lo, r.distortion28_hi),
            )
        for rate in (6, 5):
            samples = v.query(
                "data==@src and model=='chronos2' and rate==@rate and epoch in [1,4,16]"
            ).sort_values("epoch")
            for r in samples.itertuples():
                mod += row(
                    label if r.epoch == 1 and rate == 6 else "",
                    r"$10^{-" + str(rate) + r"}$" if r.epoch == 1 else "",
                    r.epoch,
                    f(r.recovered, 1),
                    f(r.g, 3),
                    f(r.predicted_distortion),
                    f(r.reused),
                    f(r.withheld),
                    f(r.distortion),
                    iv(r.distortion_lo, r.distortion_hi),
                )
    return dict(
        training=table(
            r"\textbf{The gap widened between the first and sixteenth epochs.} The columns for 16:30 and midnight give scaled CRPS on dates held out. The percentage reductions at midnight are $V_r$ on training dates and $V_w$ on the same dates held out. Both $\Gamma$ and the interval are in percentage points. Before fine-tuning, Chronos-Bolt Tiny gave the same predictions for both shares of early forecasts.",
            "training",
            "lrrrrrrrr",
            [
                "Dataset",
                r"Early (\%)",
                "Epochs",
                "16:30",
                "Midnight",
                r"$V_r$",
                r"$V_w$",
                r"$\Gamma$",
                "95\\% interval",
            ],
            std,
        ),
        historyfold=table(
            r"\textbf{Varying the history length and issue time reduced the gap after 16 epochs without extra data.} We assigned 70\% of training forecasts to the earlier time range and evaluated all four schedules at 16:30 and midnight. The first five estimates give the gap $\Gamma$ in percentage points by number of epochs. The two 95\% intervals at epoch 16 use 14 or 28 days per block. The schedules with earlier dates included nine extra windows per training example.",
            "historyfold",
            "llrrrrrrr",
            ["Dataset", "Training examples", "1", "2", "4", "8", "16", "14 days", "28 days"],
            repeat,
        ),
        modern=table(
            r"\textbf{At the higher learning rate, Chronos-2 favoured 16:30 on training dates and midnight on dates held out.} One fit with equal shares gave the percentage of pairs favouring the trained setting and the mean advantage $g$ of the assigned setting in scaled CRPS. We predicted the gap ($P$) for 70\% early forecasts. Fivefold comparisons gave percentage reductions on training dates ($V_r$) and dates held out ($V_w$). Both $P$ and the measured gap $\Gamma$ are in percentage points.",
            "modern",
            "lrrrrrrrrr",
            [
                "Dataset",
                "Rate",
                "Epochs",
                r"Pairs (\%)",
                r"$g$",
                r"$P$",
                r"$V_r$",
                r"$V_w$",
                r"$\Gamma$",
                "95\\% interval",
            ],
            mod,
        ),
    )
