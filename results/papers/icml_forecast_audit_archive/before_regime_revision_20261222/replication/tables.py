"""Recreate appendix tables in memory from the aggregate, non-identifying results."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from refit_tables import fmt, iv

sources = {"sense": "SENSE", "uci": "Portugal", "noaa": "Temperature"}
tasks = {"scale": "Time step", "history": "History length", "issue": "Issue time"}
sizes = {"tiny": "Tiny", "mini": "Mini", "ttm": "Mixer"}


def row(*args):
    return " & ".join(str(v) for v in args) + r"\\" + "\n"


def table(caption, tag, column, head, body, subhead=None):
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
        + (row(*subhead) if subhead else "")
        + r"\midrule"
        + "\n"
        + body
        + r"""\bottomrule
\end{tabular*}
\end{table}
"""
    )


def make(root):
    from condition_tables import conditions
    from new_tables import extra
    from refit_tables import additions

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
    ratio = core.cert / core.count_bound
    np.testing.assert_allclose(
        [ratio.min(), ratio.median(), ratio.max()], [4.18, 7.46, 14.14], atol=0.01
    )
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
        if src != "noaa":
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
        r"\textbf{More pairs favoured the trained setting as training progressed.} The first six percentages give the share of pairs for which the assigned settings gave lower mean CRPS than the exchanged settings on training dates. Column 0 precedes fine-tuning. The last column compares the two assignments on dates held out, with the model fitted for 16 epochs. Tiny and Mini denote Chronos-Bolt models and Mixer denotes TinyTimeMixer R2.",
        "epochs",
        "lllrrrrrrr",
        ["Dataset", "Model", "Setting", "0", "1", "4", "16", "32", "64", "Held out"],
        a,
    )
    b = table(
        r"\textbf{The assigned settings gave lower mean CRPS in every comparison after 16 epochs.} We scored both dates with the assigned settings and again after exchanging them. The mean of these scores gives the expected score under an independent assignment. The score after exchange minus the assigned score gives the advantage $g$. The bound $R_c$ applies to the mean absolute change in $D_i$. Units are scaled CRPS for electricity and degrees Celsius for temperature.",
        "losses",
        "lllrrrrr",
        ["Dataset", "Model", "Setting", "Assigned", "Independent", "Exchanged", r"$g$", r"$R_c$"],
        b,
    )
    controls = table(
        r"\textbf{After a new assignment, about half the pairs favoured the original time step.} We fine-tuned Chronos-Bolt Tiny again and either kept the new assignments fixed or exchanged them on alternate epochs. The percentages give the share of pairs favouring the original assignments or those in the first epoch of the new fit. The observed mean absolute change $\Delta$ in $D_i$ exceeded the lower bound $R_c$ in every comparison.",
        "refit",
        "llrrrr",
        ["Dataset", "Reference", r"Original (\%)", r"New (\%)", r"$R_c$", r"$\Delta$"],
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
                    fmt(q.gain),
                    iv(q.gain14_lo, q.gain14_hi),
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
                    *[fmt(x) for x in [v.rate, v.own, v.pooled, v.gain, v.later_change]],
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
                    fmt(v.pooled),
                    fmt(v.gain),
                    iv(v.gain14_lo, v.gain14_hi),
                )
        if src != "uci":
            body += "\\midrule\n"
            app += "\\midrule\n"
            scenario += "\\midrule\n"
    body = table(
        r"\textbf{The midnight update reduced CRPS on later dates at every checkpoint.} With equal shares, $M_{ij}$ gives scaled CRPS for setting $j$ on training dates assigned to setting $i$. For issue time, settings 1 and 2 denote 16:30 and midnight. For time step, they denote each mean supplied once or repeated three times. The final columns give scaled CRPS on later dates and the reduction from setting 1 to 2, with an interval based on 14-day blocks.",
        "forwardall",
        "llrrrrrrrrr",
        [
            "Dataset",
            "Setting",
            "Epochs",
            r"$M_{11}$",
            r"$M_{12}$",
            r"$M_{21}$",
            r"$M_{22}$",
            "Later 1",
            "Later 2",
            r"Gain (\%)",
            r"95\% interval",
        ],
        body,
    )
    app = table(
        r"\textbf{Alternating settings reduced average CRPS on later dates after 16 epochs.} Original and Initial give percentages of pairs favouring the original assignments or those in the first epoch of each fit. The next columns give percentage reductions in CRPS at midnight or with repeated readings. Change gives the percentage reduction in mean CRPS across both settings on later dates relative to the original fixed schedule.",
        "alternate",
        "lllrrrrr",
        [
            "Dataset",
            "Setting",
            "Schedule",
            "Original",
            "Initial",
            r"$V_r$ (\%)",
            r"Later (\%)",
            r"Change (\%)",
        ],
        app,
    )
    scenario = table(
        r"\textbf{A higher share of 16:30 forecasts reduced the apparent benefit of midnight updates.} Share gives the approximate percentage of early training forecasts. The pair count, percentage favouring the trained setting and lower bound $R_c$ use pairs with one date at each time. The percentage reductions in CRPS at midnight use all training dates ($V_r$) or all later dates. Intervals refer to later dates.",
        "allocations",
        "lrrrrrrrr",
        [
            "Dataset",
            r"Share (\%)",
            "Epochs",
            "Pairs",
            r"Favouring (\%)",
            r"$R_c$",
            r"$V_r$ (\%)",
            r"Later (\%)",
            r"95\% interval",
        ],
        scenario,
    )
    refs = pd.read_csv(Path(root) / "refits.csv")
    clip = pd.read_csv(Path(root) / "clipped.csv")
    np.testing.assert_allclose(clip.area, clip.clipped, atol=1.0e-10)
    dates = ""
    for src, label in [("sense", "SENSE"), ("uci", "Portugal")]:
        if src == "uci":
            dates += "\\midrule\n"
        part = refs[refs.data == src]
        assert len(part) == 6
        for r in part.itertuples():
            if not r.fold:
                assert np.isclose(r.shift, r.unseen - r.reused)
                assert r.positive == 75
            dates += row(
                label if r.fold == 1 else "",
                int(r.fold) if r.fold else "Combined",
                r.n_fit if r.fold else "",
                r.n_withheld if r.fold else "",
                *[fmt(x) for x in (r.reused, r.unseen, r.later)],
            )
    crossfit = table(
        r"\textbf{With 90\% early forecasts, training dates favoured 16:30 in every fit.} Negative values indicate higher CRPS at midnight. We held out a different group of pairs in each fit. The combined row compares the same dates in training ($V_r$) and held out ($V_w$). All five fits used the same later dates within each dataset.",
        "crossfit",
        "llrrrrr",
        [
            "Dataset",
            "Fit",
            "Training pairs",
            "Pairs held out",
            r"$V_r$ (\%)",
            r"$V_w$ (\%)",
            r"Later (\%)",
        ],
        dates,
    )
    return dict(
        epochs=a,
        losses=b,
        control=controls,
        forwardall=body,
        alternate=app,
        scenarios=scenario,
        crossfit=crossfit,
        **extra(root, table, row),
        **conditions(root, table, row),
        **additions(root, table, row),
    )


if __name__ == "__main__":
    tables = make(os.environ.get("AUDIT_TABLES", "tables"))
    print("\n".join(tables.values()))
