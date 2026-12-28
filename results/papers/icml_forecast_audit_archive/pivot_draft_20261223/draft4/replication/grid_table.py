"""Reproduce the appendix table from the validation choices."""

from pathlib import Path

import bias
import pandas as pd
from grid_view import MODELS

TABLES = Path(__file__).parent / "tables"


def number(value):
    if 0 < abs(value) < 0.05:
        return "$" + f"{value:.2f}" + "$"
    return "$" + f"{value:.1f}" + "$"


def make(tables=TABLES):
    data = pd.read_csv(tables / "grid_selected.csv")
    early = data.query("schedule == 'early'").set_index(
        ["model", "src", "decay"], verify_integrity=True
    )
    policy = pd.read_csv(tables / "grid_policy.csv").set_index(
        ["model", "src", "decay"], verify_integrity=True
    )
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{SENSE} & \multicolumn{5}{c}{Portugal}\\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r"Model & Rate & In & Out & Bias & Later & Refit & In & Out & Bias & Later & Refit\\",
        r"\midrule",
    ]
    for model, label in MODELS.items():
        for decay, title in (("flat", "Constant"), ("linear", "Decay")):
            fields = [label if decay == "flat" else "", title]
            for src in ("sense", "uci"):
                row = early.loc[(model, src, decay)]
                b = bias.one("bias", study="grid", src=src, model=model, trained="early", setting=f"validated {decay}").value
                fields.extend(number(v) for v in (row.train, row.held, b, row.later))
                fields.append(number(policy.loc[(model, src, decay), "combined"]))
            lines.append(" & ".join(fields) + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular*}"])


if __name__ == "__main__":
    print(make())
