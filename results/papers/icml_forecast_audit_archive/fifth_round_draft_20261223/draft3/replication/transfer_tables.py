"""Write the manuscript tables from the aggregate half-hourly comparisons."""

from pathlib import Path

import bias
import pandas as pd

ROOT = Path(__file__).parent
DATA = {"sense": "SENSE", "uci": "Portugal"}
METHODS = {
    "incumbent": "16:30 only",
    "midnight": "Midnight only",
    "native": "Sampled windows",
    "uniform": "Random origin, fixed day",
    "all_leads": "16:30, all 63 leads",
    "aligned_incumbent": "16:30, fixed positions",
    "early": "16:00 only",
    "aligned_early": "16:00, fixed positions",
}

TRAINED = {
    "incumbent": "early",
    "midnight": "late",
    "native": "windows",
    "uniform": "random",
    "all_leads": "early, all leads",
    "aligned_incumbent": "early, fixed positions",
    "early": "16:00",
    "aligned_early": "16:00, fixed positions",
}


def fmt(x, digits=1):
    rounded = f"{x:.{digits}f}"
    return "$" + (rounded if float(rounded) != 0 else rounded.lstrip("-")) + "$"


def interval(r, d=1):
    return f"{fmt(r['mean'], d)} [{fmt(r.lo, d)}, {fmt(r.hi, d)}]"


def span(r, d=1):
    return f"[{fmt(r.minimum, d)}, {fmt(r.maximum, d)}]"


def make(folder=ROOT / "tables"):
    m = pd.read_csv(folder / "transfer_metrics.csv").set_index(
        ["src", "arm", "metric"], verify_integrity=True
    )
    g = pd.read_csv(folder / "transfer_groups.csv").set_index(
        ["src", "arm", "comparison", "metric"], verify_integrity=True
    )

    def build(header, arms, cols):
        lines = [header + r"\\", r"\midrule"]
        for src, name in DATA.items():
            if src != "sense":
                lines.append(r"\midrule")
            for i, arm in enumerate(arms):
                row = [
                    name if i == 0 else "",
                    METHODS[arm],
                    *cols(src, arm, m.loc[src, arm]),
                ]
                lines.append(" & ".join(row) + r"\\")
        return "\n".join(lines)

    joint = pd.read_csv(folder / "repetitions.csv").set_index(
        ["src", "metric"], verify_integrity=True
    )

    def late(src, a, x):
        key = {
            "incumbent": "update",
            "midnight": "dedicated",
            "native": "sampled",
            "uniform": "uniform",
        }[a]
        r = joint.loc[src, key]
        assert abs(r.estimate - x.loc["new_policy", "mean"]) < 1e-7
        k = g.loc[src, a, "individual_series", "new_policy"]
        return [
            fmt(x.loc["early_loss", "mean"], 2),
            fmt(x.loc["midnight_loss", "mean"], 2),
            f"{fmt(r.estimate)} [{fmt(r.joint_lo)}, {fmt(r.joint_hi)}]",
            f"{int(k.positive)}/{int(k.n)}",
        ]

    def updates(src, a, x):
        q = bias.pick(bias.ALL, study="main", src=src, model="bolt_tiny", trained=TRAINED[a]).iloc[0]
        assert abs(q.gap - x.loc["gap", "mean"]) < 1e-3  # the same fits
        return [fmt(x.loc[k, "mean"]) for k in ("train", "held", "later")] + [
            f"{fmt(q.bias)} [{fmt(q.bias_lo)}, {fmt(q.bias_hi)}]",
            f"[{fmt(q.bias_min)}, {fmt(q.bias_max)}]",
        ]

    def distance(src, a, x):
        return [
            fmt(x.loc["gain_0", "mean"], 2),
            *(interval(x.loc[f"drop_{k}"], 2) for k in (1, 7, 15)),
        ]

    def positions(src, a, x):
        return [
            interval(x.loc[k], d)
            for k, d in (
                ("change_at_assigned", 2),
                ("change_at_midnight", 2),
                ("difference_in_attenuation", 2),
                ("assigned_cost", 1),
            )
        ]

    def repeats(src, a, x):
        return [span(x.loc[k]) for k in ("train", "held", "new_policy")] + [
            span(g.loc[src, a, "omit_group", "new_policy"])
        ]

    m = m.sort_index()
    g = g.sort_index()
    main = tuple(METHODS)[:4]
    return {
        "later": build(
            r"Dataset & Training & CRPS at 16:30 & CRPS at midnight & Reduction (\%) & Improved",
            main,
            late,
        ),
        "values": build(
            r"Dataset & Training & In-sample (\%) & Held out (\%) & Later (\%) & Bias (\%) & Range",
            METHODS,
            updates,
        ),
        "distance": build(
            r"Dataset & Training & Optimism & One reading & Seven readings & Fifteen readings",
            ("incumbent", "midnight", "early"),
            distance,
        ),
        "positions": build(
            r"Dataset & Training at & At training origin & At midnight & Difference & Cost (\%)",
            ("aligned_incumbent", "aligned_early"),
            positions,
        )
        .replace("16:30, fixed positions", "16:30")
        .replace("16:00, fixed positions", "16:00"),
        "repeats": build(
            r"Dataset & Training & In-sample (\%) & Held out (\%) & Later (\%) & Omissions (\%)",
            main,
            repeats,
        ),
    }


def check():
    out = make()
    paper = (ROOT.parent / "main.tex").read_text()
    appendix = (ROOT.parent / "supplements.tex").read_text()
    for k, t in out.items():
        assert t in appendix, k


if __name__ == "__main__":
    for key, table in make().items():
        print(key, table, sep="\n")
