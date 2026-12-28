"""Reproduce the main issue time table from the supplied aggregate scores."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PANELS = ("sense", "uci")


def estimates(file, **filters):
    data = pd.read_csv(HERE / "tables" / file)
    for column, value in {"epoch": 16, **filters}.items():
        data = data[data[column] == value]
    scores = data.set_index("data", verify_integrity=True).loc[list(PANELS)]
    gain = scores[["reused", "withheld"]].copy()
    gain.columns = ["training", "held_out"]
    gain["crps"] = (scores.withheld_early + scores.withheld_midnight) / 2
    return gain


def four_times(mode):
    # Each date contributes once per assignment when held out and three times
    # in training. Pool the scores over folds and assignments before taking ratios.
    data = pd.read_csv(HERE / "issue_times" / "tables" / "early.csv")
    data = data[(data.epoch == 16) & (data["mode"] == mode)]
    by_time = (
        data.assign(total=data.n * data.crps)
        .groupby(["source", "used", "evaluated"])[["total", "n"]]
        .sum()
    )
    scores = (by_time.total / by_time.n).unstack("evaluated")
    gain = 100 * (1 - scores["00:00"] / scores["16:30"])
    rates = gain.unstack("used").rename(columns={True: "training", False: "held_out"})
    rates["crps"] = scores.xs(False, level="used")[["16:30", "00:00"]].mean(axis=1)
    return rates.loc[list(PANELS), ["training", "held_out", "crps"]]


def rows():
    for group, label, regime in [
        ("Two issue times", "Fixed inputs", "undiluted"),
        ("", "Varied inputs", "variable_alone"),
        ("", "Fixed inputs, nine extra windows", "fixed"),
        ("", "Varied inputs, nine extra windows", "variable"),
    ]:
        yield group, label, estimates("vary_fold.csv", share=70, regime=regime)
    yield "Four issue times", "Positions relative to issue time", four_times("issue_lead")
    yield "", "Positions relative to midnight", four_times("target_clock")


def make():
    lines = [
        r"""\begin{table*}[t]
\centering
\caption{\textbf{With two issue times, the schedule that brought the gap closest to zero differed from the one with the lowest CRPS.} Training and held out give the percentage reduction in CRPS at midnight. The gap is the second reduction minus the first, in percentage points. The last column for each dataset gives mean scaled CRPS at 16:30 and midnight on the dates held out. Compare rows within each experiment. The first row differs from Table~\ref{tab:training} in loss scaling and example order. We trained Chronos-Bolt Tiny for 16 epochs with about 70\% early forecasts.}
\label{tab:summary}
\small
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{SENSE} & \multicolumn{4}{c}{Portugal}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Training schedule & Training & Held out & Gap & CRPS & Training & Held out & Gap & CRPS\\
\midrule"""
    ]
    for i, (group, label, scores) in enumerate(rows()):
        if group:
            if i:
                lines.append(r"\addlinespace[3pt]")
            lines.append(r"\multicolumn{9}{l}{\emph{" + group + r"}}\\")
        cells = []
        for v in scores.itertuples():
            cells.extend([f"${v.training:.1f}$", f"${v.held_out:.1f}$",
                          f"${v.held_out-v.training:.1f}$", f"${v.crps:.2f}$"])
        lines.append(" & ".join([label, *cells]) + r"\\")
    lines.append(r"""\bottomrule
\end{tabular*}
\end{table*}""")
    return "\n".join(lines)


if __name__ == "__main__":
    print(make())
