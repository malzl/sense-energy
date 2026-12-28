"""Numerical rows for the reversal, training and comparison tables."""

from pathlib import Path

import pandas as pd

TABLES = Path(__file__).parent / "tables"
NAMES = {"sense": "SENSE", "uci": "Portugal"}


def lines(rows):
    return "\n".join(" & ".join(row) + r"\\" for row in rows)


def repetitions():
    x = pd.read_csv(TABLES / "reversal_checks.csv")
    out = []
    for r in x[x.score == "cr"].sort_values(["data", "rep"]).itertuples():
        out.append(
            [
                NAMES[r.data],
                str(r.rep + 1),
                *[f"{a:.2f}" for a in (r.train1, r.train2, r.held1, r.held2)],
                f"{100 * r.joint14:.1f}",
                f"{100 * r.joint28:.1f}",
                str(r.positive_gap),
                str(r.early_to_late),
                str(r.late_to_early),
            ]
        )
    return lines(out)


def schedules():
    out = []
    for d, name in NAMES.items():
        for mode in ("default", "stop"):
            y = pd.read_csv(TABLES / f"bolt_{d}_{mode}_scores.csv")
            for _, r in y.iterrows():
                tag = {
                    "default": "AutoGluon schedule",
                    "selected": "Validation",
                    "matched16": "Epoch 16",
                }[r.setting]
                row = [name, tag]
                for col in ["reused", "withheld", "gap"]:
                    row.append(f"${r[col]:.1f}$ [${r[col + '_lo']:.1f}$, ${r[col + '_hi']:.1f}$]")
                row.append(f"{r['mean']:.2f}")
                out.append(row)
    return lines(out)


def paired():
    out = []
    x = pd.read_csv(TABLES / "paired_errors.csv")
    labels = {
        "bolt_time": "Issue time",
        "bolt_history": "History",
        "c2_rate5": r"Chronos-2, $10^{-5}$",
        "c2_rate6": r"Chronos-2, $10^{-6}$",
    }
    for d, name in NAMES.items():
        for c, setting in labels.items():
            for share, g in x[(x.data == d) & (x.comparison == c)].groupby("share"):
                g = g.sort_values("epoch")
                assert g.epoch.tolist() == [1, 2, 4, 8, 16]
                out.append(
                    [
                        name,
                        setting,
                        str(share),
                        *[
                            f"{g[a].mean():.2f}"
                            for a in ("zero_error", "linear_error", "full_error")
                        ],
                        *[
                            f"${a:.2f}$" if abs(a) >= 0.005 else "$0.00$"
                            for a in g.paired_difference
                        ],
                    ]
                )
    return lines(out)


def budgets():
    out = []
    x = pd.read_csv(TABLES / "matched_budget.csv")
    for ep, z in [("All", x), ("16", x[x.epoch == 16])]:
        for key, label in [("direct", "Direct split"), ("linear", "Linear"), ("projection", "$P$")]:
            f = z[key + "_flag"]
            t = z.truth
            out.append(
                [
                    ep,
                    label,
                    str(len(z)),
                    f"{z[key + '_error'].mean():.2f}",
                    str(sum(f & t)),
                    str(sum(~f & t)),
                    str(sum(f & ~t)),
                    f"{z[key + '_excess'].mean():.3f}",
                ]
            )
        excess = (-z.other_withheld).clip(lower=0).mean()
        out.append([ep,"Always midnight",str(len(z)),"--","--","--","--",f"{excess:.3f}"])
    return lines(out)


def components():
    x = pd.read_csv(TABLES / "paired_errors.csv")
    v = x[(x.epoch == 16) & (x.comparison == "bolt_time")].sort_values(["data", "share"])
    rows = []
    for r in v.itertuples():
        rows.append(
            [
                NAMES[r.data],
                str(r.share),
                *[
                    f"${a:.2f}$"
                    for a in (
                        r.baseline,
                        r.withheld,
                        r.ho_error,
                        r.pred_reused,
                        r.reused,
                        r.tr_error,
                        r.prediction - r.measured,
                    )
                ],
            ]
        )
    return lines(rows)


if __name__ == "__main__":
    for fun in [repetitions, schedules, paired, budgets, components]:
        print(fun())
        print()
