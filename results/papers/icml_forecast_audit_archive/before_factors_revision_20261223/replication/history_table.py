"""Reproduce the history comparison under random sampling from aggregate scores."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "history" / "tables"


def percent(x):
    return f"{x:.1f}".replace("-0.0", "0.0")


def make():
    lines = [
        r"""\begin{table}[htbp]
\centering\small
\caption{\textbf{Benefit of a longer history when the library sampled the forecast origin.} The columns give the percentage reduction in scaled CRPS with the longer history, before and after fine-tuning. We first compared forecasts at 16:30 on all eligible dates in each period. We then matched forecasts at origins sampled during training to forecasts at the same time 364 days later. The final column gives the change in the difference (later minus earlier) from before to after fine-tuning in percentage points, with a 95\% interval conditional on the fitted model.}
\label{tab:sampling}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrr@{}}
\toprule
& & & \multicolumn{2}{c}{Before} & \multicolumn{2}{c}{After} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Dataset & Origins & History (half hours) & Earlier & Later & Earlier & Later & Change [95\% interval]\\
\midrule"""
    ]
    for src, name in (("sense", "SENSE"), ("uci", "Portugal")):
        d = pd.read_csv(HERE / src / "estimates.csv").set_index(["period", "short", "long"])
        gaps = pd.read_csv(HERE / src / "gaps.csv").set_index(["base", "short", "long"])
        if src == "uci":
            lines.append(r"\addlinespace[3pt]")
        for a, b, label in [
            ("training", "later", "16:30"),
            ("sampled", "matched", "Sampled"),
        ]:
            for i, j, histories in [(336, 2048, "336 to 2,048"), (96, 336, "96 to 336")]:
                x = d.loc[(a, i, j), :]
                y = d.loc[(b, i, j), :]
                row = gaps.loc[(a, i, j), :]
                assert row.comparison == b
                scores = [x.before_gain, y.before_gain, x.after_gain, y.after_gain]
                np.testing.assert_allclose(row.change, (scores[3] - scores[2]) - (scores[1] - scores[0]))
                ci = rf"{percent(row.change)}\, [{percent(row.change_lo)}, {percent(row.change_hi)}]"
                cells = [f"${percent(t)}$" for t in scores]
                lines.append(" & ".join([name, label, histories, *cells, "$" + ci + "$"]) + r"\\")
                name = label = ""
    lines.append(r"""\bottomrule
\end{tabular*}
\end{table}""")
    return "\n".join(lines)


if __name__ == "__main__":
    print(make())
