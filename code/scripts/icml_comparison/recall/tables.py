"""Recreate appendix tables in memory from the aggregate, non-identifying results."""

import os
from pathlib import Path
import pandas as pd
import numpy as np

sources = {"uci": "Portugal", "noaa": "Temperature", "sense": "SENSE"}
tasks = {"scale": "Time step", "history": "History", "issue": "Issue time"}
sizes = {"tiny": "Tiny", "mini": "Mini", "ttm": "Mixer"}


def row(*args):
    return " & ".join(str(v) for v in args) + r"\\" + "\n"


def table(caption, tag, column, head, body):
    return (
        r"""\begin{table}[htbp]
\centering\small
\caption{"""
        + caption
        + "}\n"
        + r"\label{tab:"
        + tag
        + "}\n"
        + r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"
        + column
        + "@{}}\n"
        + r"\toprule"
        + "\n"
        + row(*head)
        + r"\midrule"
        + "\n"
        + body
        + r"""\bottomrule
\end{tabular*}
\end{table}
"""
    )


def make(root):
    d, r, f = [
        pd.read_csv(Path(root) / (key + ".csv")) for key in ["scores", "controls", "application"]
    ]
    assert len(d) == 256 and len(r) == 144 and len(f) == 72
    assert (d[d.subset == "reserved"].cert == 0).all() and (r.cert == 0).all()
    assert (r.actual + 1.0e-10 >= r.minimum).all()
    assert (
        np.isclose(d.value, d.other - d.matched).all()
        and np.isclose(d.advantage, 100 * (1 - d.matched / d.blind)).all()
    )
    assert np.isclose(f.pooled, 100 * (1 - (f.ab + f.bb) / (f.aa + f.ba))).all()
    assert np.isclose(f.gain, 100 * (1 - f.laterB / f.laterA)).all()
    base = d.query('subset=="fit" and regime=="fixed" and model!="ttm"')
    assert [int(((z.aa < z.ab) & (z.bb < z.ba)).sum()) for _, z in base.groupby("epoch")] == [
        0,
        1,
        10,
        16,
        18,
        18,
    ]
    core = base.query("epoch==16")
    assert len(core) == 18
    assert np.allclose(
        core[["rate", "ma", "format0", "format1", "width", "advantage"]].median(),
        [88.37, 86.64, 68.49, 67.18, 55.20, 18.68],
        atol=0.006,
    )
    runs = d.query('subset=="fit"')
    a = ""
    b = ""
    controls = ""
    for src, label in sources.items():
        first = True
        for model in sizes:
            for task, name in tasks.items():
                z = runs[
                    (runs.data == src)
                    & (runs.model == model)
                    & (runs.design == task)
                    & (runs.regime == "fixed")
                ].sort_values("epoch")
                if z.empty:
                    continue
                q = z[z.epoch == 16].iloc[0]
                held = d[
                    (d.subset == "reserved")
                    & (d.model == model)
                    & (d.regime == "fixed")
                    & (d.data == src)
                    & (d.epoch == 16)
                    & (d.design == task)
                ].iloc[0]
                h = (label if first else "", sizes[model], name)
                a += row(*h, *[f"{x:.1f}" for x in z.rate], f"{held.rate:.1f}")
                b += row(*h, *[f"{x:.3f}" for x in [q.matched, q.blind, q.other, q.value, q.cert]])
                first = False
        if src != "sense":
            a += "\\midrule\n"
            b += "\\midrule\n"
        for method in ["random2", "rotated"]:
            ref = r[
                (r.data == src)
                & (r.design == "scale")
                & (r.subset == "fit")
                & (r.epoch == 16)
                & (r.regime == method)
            ].iloc[0]
            controls += row(
                label if method == "random2" else "",
                "Independent fixed" if method == "random2" else "Alternating",
                f"{ref.rate:.1f}",
                f"{ref.own:.1f}",
                f"{ref.minimum:.3f}",
                f"{ref.actual:.3f}",
            )
    a = table(
        r"\textbf{Percentage of assignments recovered.} Each model forecasts both dates under both tasks. The first six numerical columns use training pairs. The final column shows the result on withheld pairs at 16 passes. The mixer is TinyTimeMixer R2.",
        "epochs",
        "lllrrrrrrr",
        ["Panel", "Model", "Comparison", "0", "1", "4", "16", "32", "64", "Withheld"],
        a,
    )
    b = table(
        r"\textbf{Scores and lower bounds after 16 passes.} Assigned and opposite refer to the two possible allocations. The independent column averages their scores and equals the expected score of a new fair assignment. The gap is opposite minus assigned. The last column bounds the change in paired contrasts, a different quantity. Units are points of historical mean demand or degrees Celsius.",
        "losses",
        "lllrrrrr",
        ["Panel", "Model", "Comparison", "Assigned", "Independent", "Opposite", "Gap", r"$R_c$"],
        b,
    )
    controls = table(
        r"\textbf{Direct checks against additional fits.} The two recovery columns use the original signs or the first signs of the reference fit. The lower bound from the original fit is the same against each specified independent reference. The last column gives the actual mean absolute difference between the two vectors of contrasts.",
        "refit",
        "llrrrr",
        ["Panel", "Reference", r"Original (\%)", r"Own (\%)", r"$R_c$", r"$\Delta$"],
        controls,
    )
    body = ""
    app = ""
    scenario = ""
    for src, name in [("sense", "SENSE"), ("uci", "Portugal")]:
        for task in ("issue", "scale"):
            z = f[(f.data == src) & (f.design == task) & (f.regime == "fixed")]
            for j, q in enumerate(z.itertuples()):
                body += row(
                    name if task == "issue" and not j else "",
                    tasks[task] if not j else "",
                    q.epoch,
                    *[f"{x:.2f}" for x in [q.aa, q.ab, q.ba, q.bb, q.laterA, q.laterB]],
                    f"{q.gain:.1f}",
                    f"[{q.gain14_lo:.1f}, {q.gain14_hi:.1f}]",
                )
            approw = f[(f.data == src) & (f.design == task) & (f.epoch == 16)]
            for k, reg in enumerate(["fixed", "same_start", "separate", "rotated"]):
                if reg == "separate" and task != "issue":
                    continue
                v = approw[approw.regime == reg].iloc[0]
                app += row(
                    name if task == "issue" and not k else "",
                    tasks[task] if not k else "",
                    ["Fixed", "Alternating", "New fixed", "New alternating"][k],
                    *[f"{x:.1f}" for x in [v.rate, v.own, v.pooled, v.gain, v.later_change]],
                )
        for i, reg in enumerate(["early", "fixed", "late"]):
            for e in [4, 16, 64]:
                v = f[
                    (f.data == src) & (f.design == "issue") & (f.epoch == e) & (f.regime == reg)
                ].iloc[0]
                scenario += row(
                    name if e == 4 and not i else "",
                    [90, 50, 10][i] if e == 4 else "",
                    e,
                    v.tagged_n,
                    f"{v.tagged_rate:.1f}",
                    f"{v.tagged_cert:.3f}",
                    f"{v.pooled:.1f}",
                    f"{v.gain:.1f}",
                    f"[{v.gain14_lo:.1f}, {v.gain14_hi:.1f}]",
                )
        if src != "uci":
            body += "\\midrule\n"
            app += "\\midrule\n"
            scenario += "\\midrule\n"
    body = table(
        r"\textbf{All dates under balanced training with fixed assignments.} The first two letters of each score identify the assigned task and the evaluated task. The next two scores use the later period. The gain is the percentage reduction in CRPS from task $A$ to $B$ on later dates. Intervals use 14-day periods.",
        "forwardall",
        "llrrrrrrrrr",
        [
            "Panel",
            "Task",
            "Passes",
            "AA",
            "AB",
            "BA",
            "BB",
            "Later A",
            "Later B",
            r"Gain (\%)",
            r"95\% interval",
        ],
        body,
    )
    app = table(
        r"\textbf{Initial assignment and training schedule at 16 passes.} Recovery refers to the original or the initial assignment of the current fit. Reused and later give the reduction in CRPS from the second task. The last column compares the average of both later scores with the original fixed fit. Entries are percentages.",
        "alternate",
        "lllrrrrr",
        ["Panel", "Task", "Schedule", "Original", "Own", "Reused", "Later", "Change"],
        app,
    )
    scenario = table(
        r"\textbf{Training share and the value of the update.} Share is the approximate percentage of examples at 16:30. Recovery and the bound use only the pairs with one example at each issue time. The reductions in CRPS use all dates in their respective periods. Intervals refer to later dates.",
        "allocations",
        "lrrrrrrrr",
        [
            "Panel",
            "Share",
            "Passes",
            "Pairs",
            r"Recovery (\%)",
            r"$R_c$",
            r"Reused (\%)",
            r"Later (\%)",
            r"95\% interval",
        ],
        scenario,
    )
    return dict(
        epochs=a, losses=b, control=controls, forwardall=body, alternate=app, scenarios=scenario
    )


if __name__ == "__main__":
    tables = make(os.environ.get("AUDIT_TABLES", "tables"))
    print("\n".join(tables.values()))
