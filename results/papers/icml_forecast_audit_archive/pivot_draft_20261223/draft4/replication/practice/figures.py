"""Figures on the bias of an in-sample backtest, its two factors and the ways to estimate it.

Aggregates only. Run from the replication folder: python practice/figures.py [name ...]
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bias as B  # noqa: E402
import figure_style as fs  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402

DATA = HERE / "tables"
DEST = Path(os.environ.get("AUDIT_FIGURES", HERE.parent / "figures"))
SOURCES = {"sense": "SENSE", "uci": "Portugal"}
MODELS = {"bolt": "Chronos-Bolt Tiny", "c2": "Chronos-2"}
RIDGE = "#7A7A7A"
LOOKS = {"bolt": (fs.INK, "o", "Chronos-Bolt Tiny"), "c2": ("#CC79A7", "D", "Chronos-2"), "tfm25": ("#6A4C93", "v", "TimesFM 2.5"),
         "t3": ("#56B4E9", "^", "TimesFM 3.0"), "t0": ("#E69F00", "s", "T0 gamma"), "lightgbm": ("#8C6D31", "P", "LightGBM"),
         "nhits": (fs.GREY, "X", "NHITS")}
AT = np.arange(-1, 16)  # readings that arrived after 16:30: 16:00 to midnight
CLOCK = {-1: "16:00", 3: "18:00", 7: "20:00", 11: "22:00", 15: "00:00"}
SINGLE = {"incumbent": ("trained at 16:30 only", fs.EARLY, "o", 0), "midnight": ("trained at midnight only", fs.MIDNIGHT, "^", 15)}

SPACINGS = {"hourly": ("windows an hour apart", fs.VARIED, "s"), "daily": ("windows a day apart", fs.EARLY, "o")}
NETWORKS = ("DLinear", "NHITS", "PatchTST")


def backtests(ax, d):
    """Error of the forecasts made at midnight and at noon, for both spacings, on held-out and on training days."""
    for spacing, (_, colour, marker) in SPACINGS.items():
        for sample, line, face in (("out", "-", colour), ("in", (0, (3, 1.5)), "white")):
            v = [d[spacing, f"{t}_{sample}"] for t in ("early", "late")]
            ax.plot([0, 1], v, color=colour, ls=line, lw=1.3, marker=marker, ms=4, mfc=face, mew=0.9)
    ax.set(xlim=(-0.25, 1.25))
    ax.set_xticks([0, 1], ["midnight", "noon"])


def keys():
    """Legend entries for the two spacings and for held-out and training days."""
    line = lambda **k: fs.Line2D([], [], **k)  # noqa: E731
    handles = [*(line(color=k, marker=m, ms=4, lw=1.3) for _, k, m in SPACINGS.values()),
               (line(color=fs.INK, lw=1.3), line(color=fs.INK, marker="D", ms=3.4, lw=0)),
               (line(color=fs.INK, lw=1.3, ls=(0, (2, 1.2))), line(color=fs.INK, marker="D", ms=3.4, lw=0, mfc="white", mew=0.9))]
    return handles, [*(n for n, _, _ in SPACINGS.values()), "held-out days", "training days"]


def library():
    """Figure 1: the two spacings of training windows that a default search tries, how it compares them, and what its choice costs."""
    fig = fs.figure(fs.TEXT_WIDTH, 2.0)
    a, b, c = fig.subplots(1, 3, width_ratios=[1.12, 0.98, 0.9])
    fs.heading(a, "a", "Training windows")
    for top, (spacing, step) in zip((1.12, 0), (("hourly", 1), ("daily", 24)), strict=True):
        for origin in range(0, 25, step):  # hours after the second midnight shown
            y = top + 0.88 * (1 - origin / 24)
            a.plot([origin - 24, origin], [y, y], color=fs.LIGHT, lw=0.9, solid_capstyle="butt")
            a.plot([origin, origin + 24], [y, y], color=SPACINGS[spacing][1], lw=0.9, solid_capstyle="butt")
    a.set(xlim=(-25, 49), ylim=(-0.12, 2.12))
    a.set_xticks([-24, 0, 24, 48], ["Mon\n00:00", "Tue\n00:00", "Wed\n00:00", "Thu\n00:00"])
    a.set_yticks([1.56, 0.44], ["an hour\napart", "a day\napart"])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)

    fs.heading(b, "b", "Hourly against daily windows")
    d = pd.read_csv(DATA / "library_validation.csv").set_index(["scored", "seed", "spacing"]).loss.unstack("spacing")
    change = (100 * (d.hourly / d.daily - 1)).unstack("scored")
    assert len(change) == 10
    fs.zero(b, "y")
    for x, scored in enumerate(("library", "every_hour", "midnight")):
        v = np.sort(change[scored])
        b.plot(x + 0.09 * np.array([0, 1, -1, 2, -2, 0, 1, -1, 2, -2]), v, "o", ms=3.2, color=fs.INK, mew=0, alpha=0.75, zorder=3)
        b.plot([x - 0.24, x + 0.24], [np.median(v)] * 2, color=fs.INK, lw=1.3, zorder=2)
    b.set(xlim=(-0.5, 2.5), ylim=(-55, 40), yticks=[-50, -25, 0, 25])
    b.set_xticks(range(3), ["training\norigins", "every\nhour", "midnight\nonly"])
    b.set_xlabel("Origins scored in validation")
    b.set_ylabel("Difference in loss (%)")

    fs.heading(c, "c", "Error by forecast origin")
    backtests(c, pd.read_csv(DATA / "library.csv").set_index(["spacing", "metric"]).value)
    c.set(ylim=(5, 13), yticks=[6, 8, 10, 12])
    c.set_xlabel("Forecast made at")
    c.set_ylabel("Error (% of mean load)")

    handles, names = keys()
    fig.legend([fs.Line2D([], [], color=fs.LIGHT, lw=2.2), *handles], ["history", *names], loc="outside upper center", ncol=5, handler_map={tuple: HandlerTuple(ndivide=1)})
    fs.save(fig, DEST, "library")


def library_grid():
    """Errors by forecast origin as in Figure 1c, for three networks on two datasets."""
    d = pd.read_csv(DATA / "library_grid.csv").set_index(["data", "network", "spacing", "metric"]).value
    fig = fs.figure(fs.TEXT_WIDTH, 3.3)
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    for row, (data, name) in zip(axes, (("load", "load"), ("traffic", "traffic")), strict=True):
        for k, (ax, network) in enumerate(zip(row, NETWORKS, strict=True)):
            fs.heading(ax, "abcdef"[k + 3 * (data == "traffic")], f"{network}, {name}")
            backtests(ax, d.loc[data, network])
        row[0].set_ylabel("Error (% of mean)")
    fig.supxlabel("Forecast made at", fontsize=fs.LABEL)
    handles, names = keys()
    fig.legend(handles, names, loc="outside upper center", ncol=4, handler_map={tuple: HandlerTuple(ndivide=1)})
    fs.save(fig, DEST, "library_grid")


def specialise():
    """Figure 2: accuracy on later dates and optimism at every origin, for models trained at one origin."""
    fig = fs.figure(fs.TEXT_WIDTH, 2.75)
    halves = fig.subfigures(1, 2, width_ratios=[1.12, 1])
    rows = (("skill_curves", "excess_later", (-2.6, 7.6), [0, 2.5, 5, 7.5], "Excess CRPS (%)"), ("saved_curves", "share", (0, 112), [0, 50, 100], "Optimism left (%)"))
    for h, (half, (m, model)) in enumerate(zip(halves, MODELS.items(), strict=True)):
        half.suptitle(model, fontsize=fs.LABEL)
        axes = half.subplots(2, 2, sharex=True, sharey="row")
        for k, (src, dataset) in enumerate(SOURCES.items()):
            fs.heading(axes[0, k], "abcd"[2 * h + k], dataset)
            fs.zero(axes[0, k], "y")
            for ax, (table, metric, ylim, yticks, ylabel) in zip(axes[:, k], rows, strict=True):
                d = pd.read_csv(DATA / f"{table}_{src}_{m}.csv")
                for arm, (label, colour, marker, own) in SINGLE.items():
                    v = d[(d.arm == arm) & (d.metric == metric)].set_index("at").loc[AT]
                    ax.fill_between(AT, v.lo, v.hi, color=colour, alpha=0.13, lw=0)
                    ax.plot(AT, v.value, color=colour, lw=1.3, marker=marker, ms=4.6, markevery=[own + 1], label=label)
                ax.set(xlim=(-1.6, 15.6), ylim=ylim, yticks=yticks)
                if h:
                    ax.tick_params(labelleft=False)
                elif not k:
                    ax.set_ylabel(ylabel)
            axes[1, k].set_xticks(list(CLOCK)[::2], list(CLOCK.values())[::2])
            axes[1, k].set_xticks(list(CLOCK)[1::2], minor=True)
        half.supxlabel("Forecast origin", fontsize=fs.LABEL)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    fs.save(fig, DEST, "specialise")


def ridge(src, trained, share=1.0, lam=1.0):
    """Share of optimism kept by the ridge: removal formula from one fit, and cross-fitting."""
    d = pd.read_csv(DATA / f"ridge_{src}.csv")
    d = d[(~d.fixed) & (d.share == share) & (d.lam == lam) & (d.trained == trained)].set_index("extra").loc[AT]
    own = 0 if trained == "16:30" else 15
    r = pd.DataFrame({"closed": d.predicted - d.inside, "measured": d.held - d.inside})
    return 100 * r / r.loc[own]


def origins():
    """Appendix: share of the optimism at the training origin that is left at every other origin, for two networks and the ridge."""
    fig = fs.figure(fs.TEXT_WIDTH, 1.8)
    axes = fig.subplots(1, 4, sharey=True)
    k = 0
    for src, dataset in SOURCES.items():
        for arm, label, trained in (("incumbent", "16:30", "16:30"), ("midnight", "midnight", "00:00")):
            ax = axes[k]
            fs.heading(ax, "abcd"[k], f"{dataset}, {label}")
            for m, line in (("bolt", "-"), ("c2", (0, (3, 1.5)))):
                d = pd.read_csv(DATA / f"saved_curves_{src}_{m}.csv")
                v = d[(d.arm == arm) & (d.metric == "share")].set_index("at").loc[AT]
                c = fs.MODEL_COLOURS[m]
                ax.fill_between(AT, v.lo, v.hi, color=c, alpha=0.13, lw=0)
                ax.plot(AT, v.value, color=c, ls=line, lw=1.3, label=MODELS[m])
            r = ridge(src, trained)
            ax.plot(AT, r.closed, color=RIDGE, ls=(0, (1.2, 1.2)), lw=1.2, label="ridge, removal formula")
            ax.plot(AT, r.measured, "o", ms=2.4, mfc="white", mec=RIDGE, mew=0.7, label="ridge, cross-fitted")
            ax.set(xlim=(-1.4, 15.4), ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
            ax.set_xticks(list(CLOCK)[::2], list(CLOCK.values())[::2])
            ax.set_xticks(list(CLOCK)[1::2], minor=True)
            k += 1
    axes[0].set_ylabel("Optimism (% of value\nat the training origin)")
    fig.supxlabel("Forecast origin", fontsize=fs.LABEL)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    fs.save(fig, DEST, "origins")


def similarity():
    """Share of optimism left at every origin: gradient products at the pretrained weights and cross-fitting."""
    d = pd.read_csv(DATA / "similarity.csv")
    d = d[d.kind == "scaled"].set_index(["model", "src", "arm", "at"]).sort_index()
    fig = fs.figure(fs.TEXT_WIDTH, 3.1)
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    for r, (m, key) in enumerate((("bolt", "bolt_tiny"), ("c2", "c2"))):
        k = 0
        for src, dataset in SOURCES.items():
            for arm, label in (("incumbent", "16:30"), ("midnight", "midnight")):
                ax = axes[r, k]
                fs.heading(ax, "abcdefgh"[4 * r + k], f"{dataset}, {label}")
                v = pd.read_csv(DATA / f"saved_curves_{src}_{m}.csv")
                v = v[(v.arm == arm) & (v.metric == "share")].set_index("at").loc[AT]
                q = d.loc[(key, src, arm)].loc[AT]
                ax.fill_between(AT, v.lo, v.hi, color=fs.INK, alpha=0.12, lw=0)
                ax.plot(AT, v.value, color=fs.INK, lw=1.3, label="measured by cross-fitting")
                ax.plot(AT, q.predicted, color=fs.MIDNIGHT, ls=(0, (3, 1.5)), lw=1.3, label="predicted from gradients")
                ax.set(xlim=(-1.4, 15.4), ylim=(0, 125), yticks=[0, 25, 50, 75, 100])
                ax.set_xticks(list(CLOCK)[::2], list(CLOCK.values())[::2])
                ax.set_xticks(list(CLOCK)[1::2], minor=True)
                k += 1
        axes[r, 0].set_ylabel(f"{MODELS[m]}\noptimism (%)")
    fig.supxlabel("Forecast origin", fontsize=fs.LABEL)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    fs.save(fig, DEST, "similarity")


def gradients():
    """Bias estimated from the gradients of one fit against the bias measured by cross-fitting."""
    d = pd.read_csv(DATA / "gradients.csv")
    d = d[d.kind == "mean"]  # one clipping factor per pass
    assert (d.bias > 0).all() and (d.measured_bias > 0).all()  # both axes are logarithmic
    fig = fs.figure(fs.TEXT_WIDTH, 2.35)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    ends = 0.7 * min(d.bias.min(), d.measured_bias.min()), 1.4 * max(d.bias.max(), d.measured_bias.max())
    for k, (ax, e) in enumerate(zip(axes, (1, 4, 16), strict=True)):
        v = d[d.passes == e]
        fs.heading(ax, "abc"[k], f"{e} pass" + "es" * (e > 1))
        ax.plot(ends, ends, color=fs.LIGHT, lw=0.8, zorder=1)
        for m in ("bolt", "t3", "t0"):
            q, (colour, marker, label) = v[v.model == m], LOOKS[m]
            assert len(q) == 8
            ax.plot(q.measured_bias, q.bias, marker, ms=4.4 if marker == "^" else 3.8, color=colour, mew=0, alpha=0.85, label=label, zorder=3)
        ax.set(xscale="log", yscale="log", xlim=ends, ylim=ends, aspect="equal")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda x, _: f"{x:g}")
        ax.minorticks_off()
    axes[0].set_ylabel("Estimated bias (%)")
    fig.supxlabel("Measured bias (%)", fontsize=fs.LABEL)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    fs.save(fig, DEST, "gradients")


def confirm():
    """The confirmation: bias by passes for three training origins, and optimism at every hourly origin after eight."""
    d = pd.read_csv(DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()
    arms = [("early", "trained at 16:00", fs.EARLY, "o"), ("late", "trained at midnight", fs.MIDNIGHT, "^"),
            ("random", "trained at random origins", fs.VARIED, "s")]
    sets = {"m_dense": ("Madrid traffic", "-", None), "gfc12": ("Load in 11 zones", (0, (3, 1.5)), "white")}
    epochs, hours = [1, 2, 4, 8], np.arange(9, -1, -1)  # hours before midnight
    fig = fs.figure(fs.TEXT_WIDTH, 2.2)
    axes = fig.subplots(1, 3)
    fs.heading(axes[0], "a", "Bias")
    for src, (_, line, face) in sets.items():
        for arm, _, colour, marker in arms:
            v = [B.one("bias", study="confirm", src=src, trained=arm, setting="all", passes=e).value for e in epochs]
            axes[0].plot(epochs, v, color=colour, ls=line, lw=1.3, marker=marker, ms=3.4, mew=0.9, mfc=face or colour)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(epochs, epochs)
    axes[0].minorticks_off()
    axes[0].set_xlabel("Passes over each target")
    axes[0].set_ylabel("Bias (%)")
    for k, (src, (dataset, line, face)) in enumerate(sets.items(), 1):
        fs.heading(axes[k], "abc"[k], dataset)
        for arm, label, colour, marker in arms:
            v = d.loc[[(src, arm, 8, f"optimism_{h}") for h in hours]]
            axes[k].fill_between(-hours, v.lo, v.hi, color=colour, alpha=0.12, lw=0)
            axes[k].plot(-hours, v.value, color=colour, ls=line, lw=1.3, marker=marker, ms=3.4, mew=0.9, mfc=face or colour, label=label)
        axes[k].set_xticks([-8, -4, 0], ["16:00", "20:00", "00:00"])
        axes[k].set_xticks([-6, -2], minor=True)
        axes[k].set_xlabel("Forecast origin")
        axes[k].set_ylabel("Optimism (scaled CRPS)")
        axes[k].set_ylim(bottom=min(0, axes[k].get_ylim()[0]))
    for ax in axes:
        fs.zero(ax, "y")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    fs.save(fig, DEST, "confirm")


def training():
    """Figure 4: errors at both origins by the number of passes, optimism against the summed learning rate, and bias by budget."""
    fig = fs.figure(fs.TEXT_WIDTH, 2.1)
    e, a, c = fig.subplots(1, 3, width_ratios=[0.92, 1, 1.02])
    looks = {"sense": ("SENSE", "-", None), "uci": ("Portugal", (0, (3, 1.5)), "white")}

    fs.heading(e, "a", "Held-out error")
    fs.zero(e, "y")
    d = pd.read_csv(DATA / "studies_passes.csv").query("arm == 'early' and share == 1 and model == 'bolt_tiny'").set_index(["src", "metric", "stage"]).value.sort_index()
    passes = [1, 2, 4, 8, 16]
    for src, (_, line, face) in looks.items():
        for metric, colour, marker in (("out_early", fs.EARLY, "o"), ("out_late", fs.MIDNIGHT, "^")):
            v = d.loc[src, metric].loc[1:5].to_numpy()
            e.plot(passes, 100 * (v / v[0] - 1), color=colour, ls=line, lw=1.3, marker=marker, ms=3.6, mew=0.9, mfc=face or colour)
    e.set_xscale("log", base=2)
    e.set_xticks(passes, passes)
    e.minorticks_off()
    e.set(ylim=(-9, 26), yticks=[-5, 0, 5, 10, 15])
    e.set_xlabel("Passes over each target")
    e.set_ylabel("Change since first pass (%)")
    e.legend(handles=[fs.Line2D([], [], color=c_, marker=k, ms=3.6, lw=1.3, label=n) for n, c_, k in (("forecast at midnight", fs.MIDNIGHT, "^"), ("forecast at 16:30", fs.EARLY, "o"))],
             loc="upper left", bbox_to_anchor=(0.03, 1.0), labelspacing=0.25, borderpad=0.1)

    fs.heading(a, "b", "Optimism acquired")
    every = pd.concat([B.ALL[B.ALL.study != "grid"], B.fixed().query("not setting.str.startswith('0.001')")])
    every = every[(every.trained == "early") & (every.axis == "origin") & every.src.isin(list(SOURCES)) & (every.dose > 0) & (every.study != "main")]
    every = every.assign(form=np.select([every.setting.str.endswith("linear"), every.setting == "default budget"], ["falling", "default"], "constant"))
    lora = (LOOKS["c2"][0], "*", "Chronos-2, LoRA")
    for model, (colour, marker, _) in (("bolt_tiny", LOOKS["bolt"]), ("c2", LOOKS["c2"]), ("c2_lora", lora), ("tfm25", LOOKS["tfm25"])):
        size = {"*": 3.6, "v": 3.0, "o": 2.5, "D": 2.4}[marker]
        for form, line in (("constant", "-"), ("falling", (0, (2, 1.2)))):
            for _, v in every[(every.model == model) & (every.form == form)].groupby(["study", "setting"]):
                assert (v.groupby("passes").size() == 2).all()  # both datasets
                x = np.exp(np.log(v[["dose", "acquired"]].clip(lower=1e-6)).groupby(v.passes).mean()).to_numpy()
                a.plot(1e-5 * x[:, 0], x[:, 1], marker=marker, ls=line, lw=0.6, ms=size, color=colour, mew=0, alpha=0.8, zorder=3)
        v = every[(every.model == model) & (every.form == "default")]
        a.plot(1e-5 * v.dose, v.acquired, marker, ms=2.4 * size, color=colour, mec="white", mew=0.8, zorder=4)
    a.set(xscale="log", yscale="log", ylim=(0.007, 110), xlim=(6e-7, 3e-3))
    a.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    a.minorticks_off()
    a.set_xlabel("Learning rate summed over passes")
    a.set_ylabel("Optimism (%)")
    a.legend(handles=[fs.Line2D([], [], color=fs.INK, lw=0.9, label="constant"), fs.Line2D([], [], color=fs.INK, lw=0.9, ls=(0, (2, 1.2)), label="falling"),
                      fs.Line2D([], [], marker="o", ms=5.6, color=fs.INK, mec="white", mew=0.8, lw=0, label="default"),
                      fs.Line2D([], [], marker="*", ms=4.4, color=lora[0], mew=0, lw=0, label="LoRA")],
             loc="lower right", handlelength=1.5, labelspacing=0.25, borderpad=0.1)

    fs.heading(c, "c", "Bias by training budget")
    rows = [("default", "early", "random", "Chronos-Bolt\nTiny, default"), ("chronos2", "early", None, "Chronos-2,\ndefault"),
            ("trees", "default", None, "LightGBM,\ndefault"), ("trees", "large", "large_both", "LightGBM,\nlarger")]
    for i, (study, single, several, _) in enumerate(rows):
        arms = [(single, fs.EARLY, "o")] + ([(several, fs.VARIED, "s")] if several else [])
        for j, (arm, colour, marker) in enumerate(arms):
            for k, src in enumerate(SOURCES):
                r = B.one("bias", study=study, src=src, **{"setting" if study == "trees" else "trained": arm})
                y = i + (0.2 * k - 0.1) + (0.4 * j - 0.2 if several else 0)
                c.plot([r.lo, r.hi], [y, y], color=colour, lw=1.1, solid_capstyle="butt", zorder=2)
                c.plot(r.value, y, marker, ms=3.6, mfc="white" if k else colour, mec=colour, mew=0.9, zorder=3)
    for face, label in ((fs.INK, "SENSE"), ("white", "Portugal")):
        c.plot([], [], "o", ms=3.6, mfc=face, mec=fs.INK, mew=0.9, label=label)
    c.set_yticks(range(len(rows)), [r[-1] for r in rows])
    c.set_ylim(len(rows) - 0.5, -0.5)
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.axvline(0, color=fs.INK, lw=0.6, zorder=1)
    c.set_xlabel("Bias (%)")
    c.legend(loc="upper right")
    used = [LOOKS[k] for k in ("bolt", "c2", "tfm25")]
    names = [fs.Line2D([], [], marker=m, ms=4.2, lw=0, color=k, label=n) for k, m, n in used]
    fig.legend(handles=names, loc="outside upper center", ncol=len(names), handlelength=1, columnspacing=1.4)
    fs.save(fig, DEST, "training")


def factors():
    """Appendix: both factors of the bias for the comparisons with one training budget each."""
    fig = fs.figure(0.62 * fs.TEXT_WIDTH, 2.4)
    b = fig.subplots()
    x = np.geomspace(0.8, 110, 300)
    for level in (1, 3, 10, 30):
        y = 100 * level / x
        b.plot(x[y <= 104], y[y <= 104], color=fs.LIGHT, lw=0.8, zorder=1)
    points = B.compared()
    assert len(points) == 40
    for r in points.itertuples():
        colour, marker, _ = LOOKS[r.model.replace("bolt_tiny", "bolt")]
        b.plot(r.acquired, 100 * r.bias / r.acquired, marker, color=colour, ms=3.6 if marker in "osD" else 4.4, mew=0, alpha=0.85, zorder=3)
    b.set(xscale="log", xlim=(0.8, 110), ylim=(0, 104))
    b.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    b.minorticks_off()
    b.set_xlabel("Optimism (%)")
    b.set_ylabel("Share lost (%)")
    names = [fs.Line2D([], [], marker=m, ms=4.2, lw=0, color=k, label=n) for k, m, n in LOOKS.values()]
    fig.legend(handles=names, loc="outside right center", ncol=1, handlelength=1)
    fs.save(fig, DEST, "factors")


def shares():
    """Bias of the dates trained at each origin and of all dates, by the share trained at 16:30: seven configurations and the ridge."""
    d = B.shares().query("setting == 'common' and decay == 'flat'").set_index(["model", "src", "dates", "metric"]).sort_index()
    names = {"bolt_tiny": "Chronos-Bolt Tiny", "bolt_mini": "Chronos-Bolt Mini", "c2": "Chronos-2", "c2_lora": "Chronos-2 (LoRA)",
             "ttm": "TinyTimeMixer R2", "linear": "Linear", "patch": "PatchTST variant"}
    groups = [("at_1630", "dates trained at 16:30", fs.EARLY, "o", (10, 30, 50, 70, 90)), ("at_midnight", "dates trained at midnight", fs.MIDNIGHT, "^", (10, 30, 50, 70, 90)),
              ("all", "all dates", fs.VARIED, "s", (0, 10, 30, 50, 70, 90, 100))]
    looks = {"sense": ("SENSE", -1.6), "uci": ("Portugal", 1.6)}
    fig = fs.figure(fs.TEXT_WIDTH, 3.4)
    axes = fig.subplots(2, 4, sharex=True).ravel()

    def draw(ax, at, off, v, lo, hi, colour, marker, hollow, line):
        if lo is not None:
            ax.vlines(at + off, lo, hi, color=colour, lw=0.7, alpha=0.6, zorder=2)
        if line is not None:
            ax.plot(at + off, line, color=colour, lw=0.9, ls=(0, (1.2, 1.2)), zorder=2)
        ax.plot(at + off, v, marker, ms=3.4 if marker == "^" else 3.0, mfc="white" if hollow else colour, mec=colour, mew=0.8, zorder=3)

    for k, (model, name) in enumerate(names.items()):
        ax, end = axes[k], 31 if k < 5 else 42
        fs.heading(ax, "abcdefg"[k], name)
        for src, (_, off) in looks.items():
            for dates, _, colour, marker, at in groups:
                v = d.loc[[(model, src, dates, f"bias_{s}") for s in at]]
                assert -end < v.lo.min() and v.hi.max() < end
                draw(ax, np.array(at), off, v.value, v.lo, v.hi, colour, marker, src == "uci", None)
        ax.set(ylim=(-end, end), yticks=(-20, 0, 20) if k < 5 else (-40, -20, 0, 20, 40))
    ax = axes[7]
    fs.heading(ax, "h", "Ridge regression")
    for src, (_, off) in looks.items():
        r = pd.read_csv(DATA / f"ridge_shares_{src}.csv").query("lam == 1").groupby(["dates", "share"]).mean(numeric_only=True)
        closed, found = r.distance + r["size"], r.measured_early - r.measured_late
        for dates, _, colour, marker, at in groups:
            a, b = (100 * x[dates].loc[list(at)] / x["all"][100] for x in (closed, found))
            draw(ax, np.array(at), off, b, None, None, colour, marker, src == "uci", a)
    ax.set_ylim(-215, 300)
    ax.set_ylabel("Difference (%)")
    for ax in axes:
        fs.zero(ax, "y")
        ax.set_xticks([0, 50, 100])
        ax.set_xticks([10, 30, 70, 90], minor=True)
    for ax in axes[[0, 4]]:
        ax.set_ylabel("Bias (%)")
    fig.supxlabel("Dates trained at 16:30 (%)", fontsize=fs.LABEL)
    handles = [fs.Line2D([], [], marker=m, ms=4.2, lw=0, color=c, label=n) for _, n, c, m, _ in groups]
    handles += [fs.Line2D([], [], marker="o", ms=4.2, lw=0, mfc=f, mec=fs.INK, mew=0.9, label=n) for f, n in ((fs.INK, "SENSE"), ("white", "Portugal"))]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, handlelength=1, columnspacing=1.2)
    fs.save(fig, DEST, "shares")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["library", "library_grid", "specialise", "training", "origins", "factors", "shares", "confirm", "similarity", "gradients"]:
        globals()[name]()
