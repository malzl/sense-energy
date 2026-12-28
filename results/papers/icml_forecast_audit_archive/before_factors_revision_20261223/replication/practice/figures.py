"""Figures on why optimism depends on the forecast origin, how it grows and how to spot it.

Aggregates only. Run from the replication folder: python practice/figures.py [name ...]
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figure_style as fs  # noqa: E402

DATA = HERE / "tables"
DEST = Path(os.environ.get("AUDIT_FIGURES", HERE.parent / "figures"))
SOURCES = {"sense": "SENSE", "uci": "Portugal"}
MODELS = {"bolt": "Chronos-Bolt Tiny", "c2": "Chronos-2"}
RIDGE = "#7A7A7A"
AT = np.arange(-1, 16)  # readings that arrived after 16:30: 16:00 to midnight
CLOCK = {-1: "16:00", 3: "18:00", 7: "20:00", 11: "22:00", 15: "00:00"}


def ridge(src, trained, share=1.0, lam=1.0):
    """Share of optimism kept by the ridge: closed form from one fit, and measured by cross-fitting."""
    d = pd.read_csv(DATA / f"ridge_{src}.csv")
    d = d[(~d.fixed) & (d.share == share) & (d.lam == lam) & (d.trained == trained)].set_index("extra").loc[AT]
    own = 0 if trained == "16:30" else 15
    r = pd.DataFrame({"closed": d.predicted - d.inside, "measured": d.held - d.inside})
    return 100 * r / r.loc[own]


def origins():
    """Figure 2: share of the optimism at the training origin that is left at every other origin."""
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
            ax.plot(AT, r.closed, color=RIDGE, ls=(0, (1.2, 1.2)), lw=1.2, label="ridge, closed form")
            ax.plot(AT, r.measured, "o", ms=2.4, mfc="white", mec=RIDGE, mew=0.7, label="ridge, measured")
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
    """Gap estimated from the gradients of one fit against the gap measured by cross-fitting."""
    d = pd.read_csv(DATA / "gradients.csv")
    d = d[d.kind == "mean"]  # one clipping factor per pass
    assert (d.gap > 0).all() and (d.measured_gap > 0).all()  # both axes are logarithmic
    fig = fs.figure(fs.TEXT_WIDTH, 2.35)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    looks = {"bolt": (fs.INK, "o", "Chronos-Bolt Tiny"), "t3": ("#56B4E9", "^", "TimesFM 3.0"), "t0": ("#E69F00", "s", "T0 gamma")}
    ends = 0.7 * min(d.gap.min(), d.measured_gap.min()), 1.4 * max(d.gap.max(), d.measured_gap.max())
    for k, (ax, e) in enumerate(zip(axes, (1, 4, 16), strict=True)):
        v = d[d.passes == e]
        fs.heading(ax, "abc"[k], f"{e} pass" + "es" * (e > 1))
        ax.plot(ends, ends, color=fs.LIGHT, lw=0.8, zorder=1)
        for m, (colour, marker, label) in looks.items():
            q = v[v.model == m]
            if len(q):
                ax.plot(q.measured_gap, q.gap, marker, ms=4.4 if marker == "^" else 3.8, color=colour, mew=0, alpha=0.85, label=label, zorder=3)
        ax.set(xscale="log", yscale="log", xlim=ends, ylim=ends, aspect="equal")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda x, _: f"{x:g}")
        ax.minorticks_off()
    axes[0].set_ylabel("Estimated gap (points)")
    fig.supxlabel("Measured gap (points)", fontsize=fs.LABEL)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    fs.save(fig, DEST, "gradients")


def confirm():
    """The confirmation: gap by passes for three training origins, and optimism at every hourly origin after eight."""
    d = pd.read_csv(DATA / "confirm.csv").set_index(["src", "arm", "passes", "metric"], verify_integrity=True).sort_index()
    arms = [("early", "trained at 16:00", fs.EARLY, "o"), ("late", "trained at midnight", fs.MIDNIGHT, "^"),
            ("random", "trained at random origins", fs.VARIED, "s")]
    sets = {"m_dense": ("Madrid traffic", "-", None), "gfc12": ("Load in 11 zones", (0, (3, 1.5)), "white")}
    epochs, hours = [1, 2, 4, 8], np.arange(9, -1, -1)  # hours before midnight
    fig = fs.figure(fs.TEXT_WIDTH, 2.2)
    axes = fig.subplots(1, 3)
    fs.heading(axes[0], "a", "In-sample gap")
    for src, (_, line, face) in sets.items():
        for arm, _, colour, marker in arms:
            v = [d.loc[(src, arm, e, "gap"), "value"] for e in epochs]
            axes[0].plot(epochs, v, color=colour, ls=line, lw=1.3, marker=marker, ms=3.4, mew=0.9, mfc=face or colour)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(epochs, epochs)
    axes[0].minorticks_off()
    axes[0].set_xlabel("Passes over each target")
    axes[0].set_ylabel("In-sample gap (points)")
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


def studies(name):
    d = pd.read_csv(DATA / f"studies_{name}.csv")
    return d.set_index(["src", "model", "arm", "share", "stage", "metric"], verify_integrity=True).sort_index()


def passes():
    """Figure 3: the in-sample gap against passes over each target, by archive size and model, and for training recipes."""
    epochs = [1, 2, 4, 8, 16]
    fig = fs.figure(fs.TEXT_WIDTH, 1.9)
    a, b, c = fig.subplots(1, 3, width_ratios=[1, 1, 1.15])

    d = pd.read_csv(HERE.parent / "domains/tables/estimates.csv", dtype={"stage": str})
    d = d[d.metric == "gap_pp"].set_index(["arm", "stage", "model", "source"]).value.sort_index()
    fs.heading(a, "a", "Three models, eight datasets")
    for arm, colour, marker, label in (("fixed", fs.EARLY, "o", "earlier origin only"),
                                       ("alternate", fs.VARIED, "s", "alternating origins")):
        y = pd.concat([d.loc[arm, str(e)].rename(e) for e in epochs], axis=1)
        assert y.shape == (24, 5)
        a.plot(epochs, y.T, color=colour, lw=0.5, alpha=0.3, zorder=2)
        a.plot(epochs, y.median(), color=colour, lw=1.6, marker=marker, ms=4, label=label, zorder=3)
    a.set_ylabel("In-sample gap (points)")

    fs.heading(b, "b", "Archive size and model")
    z = studies("passes")
    other = pd.read_csv(DATA / "crossed.csv").set_index(["model", "src", "share", "metric", "passes"]).value.sort_index()
    shades = {1.0: ("#8A3C00", "all days"), 0.25: (fs.EARLY, "a quarter"), 0.0625: ("#F0A068", "a sixteenth")}  # darker for more days
    for share, (colour, _) in shades.items():
        for src in SOURCES:
            look = dict(color=colour, lw=1.2, marker="o", ms=3.2, mew=0.9, mfc=colour if src == "sense" else "white")
            b.plot(epochs, z.loc[(src, "bolt_tiny", "early", share)].xs("gap", level="metric").value.loc[1:], **look)
            if share < 1:
                q = other.loc["tfm25", src, share, "gap"].loc[1:]
                b.plot(q.index, q, ls=(0, (3, 1.5)), **look)
    sizes = [b.plot([], [], color=c, lw=1.2, label=label)[0] for c, label in shades.values()]
    lines = [b.plot([], [], color=fs.INK, lw=1.2, ls=line, label=label)[0]
             for line, label in (((0, (3, 1.5)), "TimesFM 2.5"), ("-", "Chronos-Bolt Tiny"))]
    b.set_yscale("log")
    b.set_ylim(0.12, 600)
    b.set_yticks([1, 10, 100], [1, 10, 100])
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(epochs, epochs)
        ax.minorticks_off()
        ax.set_xlabel("Passes over each target")
    a.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0.5)
    a.legend(loc="upper left")
    b.add_artist(b.legend(handles=sizes, loc="upper left"))
    b.legend(handles=lines, loc="lower right")

    fs.heading(c, "c", "Training recipes, all days")
    rows = [("default", "bolt_tiny", "early", "random", "Chronos-Bolt\nTiny, default"), ("chronos2", "c2", "early", None, "Chronos-2,\ndefault"),
            ("trees", "lightgbm", "default", None, "LightGBM,\ndefault"), ("trees", "lightgbm", "large", "large_both", "LightGBM,\nlarger")]
    for i, (study, model, single, several, _) in enumerate(rows):
        v = studies(study).xs("gap", level="metric").xs(1.0, level="share")
        arms = [(single, fs.EARLY, "o")] + ([(several, fs.VARIED, "s")] if several else [])
        for j, (arm, colour, marker) in enumerate(arms):
            for k, src in enumerate(SOURCES):
                r = v.loc[(src, model, arm, 0 if study == "trees" else 1)]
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
    c.set_xlabel("In-sample gap (points)")
    c.legend(loc="upper right")
    fs.save(fig, DEST, "passes")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["origins", "passes", "confirm", "similarity", "gradients"]:
        globals()[name]()
