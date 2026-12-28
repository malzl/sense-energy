"""Anonymous figures from aggregate results. No series are read.

Every figure is drawn at its printed width (see figure_style.py), so type sizes are the printed sizes. The plots
carry data, axes, legends, facet names and panel letters; explanations and quoted numbers belong in the captions.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figure_style as fs
from figure_style import (BOLT_TIME, EARLY, FAINT, GREY, INK, KEY, LABEL, LIGHT, MIDNIGHT, PASS_SIZES, SMALL,
                          TEXT_WIDTH, WIDTHS, heading, plt, reference)

HOME = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AUDIT_TABLES", HOME / "tables"))
FIG = Path(os.environ.get("AUDIT_FIGURES", HOME / "figures"))
FIG.mkdir(parents=True, exist_ok=True)

# Light tints of the two issue-time colours, for boxes that carry text in ink.
EARLY_TINT = "#F5C9A9"
MIDNIGHT_TINT = "#B3D5EC"


def save(fig, key):
    fs.save(fig, FIG, key)


def design():
    """Figure 1. a: the two forecast origins (to scale except for the broken history). b: the benefit of updating the
    16:30 forecast of Chronos-Bolt Tiny, fine-tuned at 16:30, as each new reading arrives, in SENSE."""
    width, height = TEXT_WIDTH, 1.85
    fig = plt.figure(figsize=(width, height))
    left_w = 3.72
    low = 0.02
    ax = fig.add_axes([0, 0, left_w / width, 1])
    ax.set(xlim=(0, left_w), ylim=(low, low + height))
    ax.axis("off")

    def text(x, y, s, size=SMALL, **kw):
        ax.text(x, y, s, fontsize=size, color=INK, va="center", **kw)

    top = 1.70
    ax.text(0, top, "a", fontsize=LABEL, fontweight="bold", color=INK, va="center")
    ax.text(0.16, top, "Two forecasts of the same day", fontsize=LABEL, color=INK, va="center")
    w, gap, h = 0.0295, 0.0075, 0.2
    x0 = 0.86
    hist = [x0 + k * w for k in range(10)] + [x0 + 0.42 + k * w for k in range(10)]
    extra0 = hist[-1] + w + 0.05
    extra = [extra0 + k * w for k in range(15)]
    target0 = extra[-1] + w + 0.05
    target = [target0 + k * w for k in range(48)]
    rows = [(1.17, "16:30", EARLY), (0.78, "midnight", MIDNIGHT)]
    for y, name, colour in rows:
        ax.add_patch(Rectangle((0, y - 0.055), 0.11, 0.11, fc=colour, ec="none"))
        text(0.17, y, name, LABEL)
        for x in hist:
            ax.add_patch(Rectangle((x, y - h / 2), w - gap, h, fc=LIGHT, ec="none"))
        for x in extra:
            if name == "midnight":
                ax.add_patch(Rectangle((x, y - h / 2), w - gap, h, fc=MIDNIGHT, ec="none"))
            else:
                ax.add_patch(Rectangle((x, y - h / 2), w - gap, h, fc="white", ec=LIGHT, lw=0.4))
        for x in target:
            ax.add_patch(Rectangle((x, y - h / 2), w - gap, h, fc="white", ec=GREY, lw=0.3))
        xb = hist[9] + w + 0.085
        for dx in (-0.03, 0.03):
            ax.plot([xb + dx - 0.025, xb + dx + 0.025], [y - h / 2 - 0.02, y + h / 2 + 0.02], color=INK, lw=0.6)
    edges = [hist[0], extra0, target0, target[-1] + w - gap]
    for lo, hi, s in [(edges[0], edges[1] - 0.05, "336 readings\n(7 days)"), (edges[1], edges[2] - 0.05, "15 new\nreadings"),
                      (edges[2], edges[3], "48 target half hours")]:
        ax.text((lo + hi) / 2, 1.31, s, fontsize=SMALL, color=INK, ha="center", va="bottom", linespacing=1.1)
    ya = 0.54
    ax.plot([edges[0], edges[3]], [ya, ya], color=INK, lw=0.6)
    for x, s in [(extra0 - 0.025, "16:30"), (target0 - 0.025, "00:00"), (edges[3], "24:00")]:
        ax.plot([x, x], [ya, ya - 0.04], color=INK, lw=0.6)
        text(x, ya - 0.13, s, ha="center")
    for x in (target0 - 0.025, edges[3]):
        ax.plot([x, x], [ya + 0.03, 1.31], color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=0)

    # b: the headline comparison, read from the same aggregate table as the appendix figure.
    z = pd.read_csv(DATA / "issue_values.csv").set_index(["model", "src", "arm", "metric", "extra"]).sort_index()
    b = fig.add_axes([4.50 / width, 0.30, 2.05 / width, 0.53])
    fig.text(4.02 / width, (top - low) / height, "b", fontsize=LABEL, fontweight="bold", color=INK, va="center")
    fig.text(4.18 / width, (top - low) / height, "Benefit of updating, SENSE", fontsize=LABEL, color=INK, va="center")
    fs.zero(b, "y")
    curves = [("train", "training dates", fs.TRAIN_RECORDS, "-"),
              ("held", "same dates, held out", fs.WITHHELD, (0, (3, 1.5))),
              ("later", "later dates", fs.LATER, "-")]
    for metric, label, colour, style in curves:
        v = z.loc["bolt", "sense", "incumbent", metric].sort_index().loc[0:15]
        np.testing.assert_array_equal(v.index, np.arange(16))
        assert abs(v["mean"].iloc[0]) < 1e-8
        b.plot(v.index, v["mean"], color=colour, lw=1.3, ls=style, label=label, solid_capstyle="butt")
    b.set(xlim=(0, 15), xticks=fs.READING_TICKS[::1], ylim=(-7, 5), yticks=[-6, -3, 0, 3])
    b.set_xticklabels(fs.READING_TIMES, fontsize=SMALL)
    b.tick_params(axis="x", labelrotation=0)
    b.set_xlabel("Forecast origin of the update")
    b.set_ylabel("Reduction in\nCRPS (%)")
    b.legend(loc="upper left", fontsize=SMALL, handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
    save(fig, "design")


def walk():
    """Figure 10. The excess of the net count above the cutoff c; R_c(X) is its area divided by n."""
    f = pd.read_csv(DATA / "example.csv")
    x = f.threshold.values
    y = (f.above - f.below).values
    h = f.c.iloc[0]
    a = pd.read_csv(DATA / "scores.csv")
    (row,) = a.query(
        "data == 'sense' and design == 'scale' and model == 'tiny' and "
        "epoch == 16 and regime == 'fixed' and subset == 'fit'"
    ).itertuples()
    assert row.c == h and row.k == f.above.iloc[0] and row.n == f.above.iloc[0] + f.below.iloc[0]
    # The caption quotes R_c(X) = Area / n = row.cert, the integral over the original breakpoints.
    assert row.n == 712 and round(row.cert, 2) == 1.09
    fig = fs.figure(WIDTHS["distance"], 2.0)
    ax = fig.add_subplot()
    ax.fill_between(x, h, y, where=y >= h, step="post", color="#D9D9D9", lw=0)
    ax.step(x, y, where="post", lw=1.0, c=INK)
    reference(ax, h)
    ax.set(xlim=(0, 8), ylim=(0, 570), xticks=[0, 2, 4, 6, 8], yticks=[0, h, 200, 300, 400, 500],
           xlabel=r"Threshold $t$ (scaled CRPS)", ylabel="Net count of pairs")
    save(fig, "distance")


ds = {"sense": "SENSE", "uci": "Portugal", "noaa": "US temperature"}
names = {"scale": "Time step", "history": "History length", "issue": "Issue time"}


def gap_comparison():
    """Figure 4. Predicted against measured gap; equal physical scales on both axes of each panel."""
    from gap_comparison import load

    points = load(DATA)
    assert len(points) == 90 and (points.share == 50).sum() == 20
    assert np.allclose(points[points.share == 50].prediction, 0)
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.78), layout="constrained")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1]})
    ranges = [(-21, 25), (-1, 13.4), (-1, 13.4)]
    ticks = [[-20, -10, 0, 10, 20], [0, 3, 6, 9, 12], [0, 3, 6, 9, 12]]
    headings = ["All comparisons", "SENSE, 70% share", "Portugal, 70% share"]
    for k, (ax, src) in enumerate(zip(axes, [None, "sense", "uci"])):
        heading(ax, "abc"[k], headings[k])
        lo, hi = ranges[k]
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks[k], yticks=ticks[k], aspect="equal")
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
        if k == 0:
            fs.zero(ax, "x")
            fs.zero(ax, "y")
            ax.set_ylabel("Measured gap (percentage points)")
            equal = points[points.share == 50]
            for group, _label, _c, marker in KEY:
                d = equal[equal.comparison == group]
                ax.scatter(d.prediction, d.measured, s=13, marker=marker, facecolors="none", edgecolors=GREY,
                           lw=0.6, zorder=2)
            unequal = points[points.share != 50]
            for group, _label, c, marker in KEY:
                d = unequal[unequal.comparison == group]
                ax.scatter(d.prediction, d.measured, s=13, marker=marker, c=c, edgecolors="none", alpha=0.85,
                           zorder=3)
        else:
            for group, _label, c, marker in KEY:
                d = points[(points.comparison == group) & (points.data == src) & (points.share == 70)]
                d = d.sort_values("epoch")
                assert d.epoch.tolist() == [1, 2, 4, 8, 16]
                ax.plot(d.prediction, d.measured, color=c, lw=0.8, alpha=0.8, zorder=2)
                ax.scatter(d.prediction, d.measured, s=PASS_SIZES, marker=marker, c=c, edgecolors="none",
                           alpha=[0.45, 0.55, 0.7, 0.85, 1.0], zorder=3)
    fig.get_layout_engine().set(rect=(0, 0.235, 1, 0.74))
    fig.text(0.5, 0.185, "Predicted gap (percentage points)", ha="center", va="center", fontsize=LABEL)
    handles = fs.key_handles(KEY)
    handles.append(Line2D([], [], marker="o", ms=5, lw=0, mfc="none", mec=GREY, mew=0.6,
                          label="equal training shares"))
    handles.append(Line2D([], [], color=GREY, lw=0.8, ls=(0, (3, 2)), label="exact agreement"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    save(fig, "gap_comparison")


def learning():
    """Outside the manuscript; kept in its original style."""
    import matplotlib as mpl

    navy, blue, green, gray, lav = "#142f4b", "#196eaa", "#008878", "#697988", "#8a5496"
    d = pd.read_csv(DATA / "scores.csv")
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8}):
        fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.07), sharey=True)
        passes = np.array([0, 1, 4, 16, 32, 64])
        x = np.r_[-1.40, np.log2(passes[1:])]
        for j, (key, label) in enumerate(ds.items()):
            ax = axes[j]
            ax.set_title("abc"[j] + "   " + label, loc="left", fontsize=8.5, fontweight="bold", pad=7)
            sub = d[(d.model == "tiny") & (d.regime == "fixed") & (d.data == key)]
            np.testing.assert_allclose(sub.rate, 100 * sub.k / sub.n)
            m = sub[sub.subset == "reserved"].pivot(index="epoch", columns="design", values="rate").sort_index()
            np.testing.assert_array_equal(m.index.to_numpy(), passes)
            low, high = m.min(axis=1).to_numpy(), m.max(axis=1).to_numpy()
            ax.fill_between(x[1:], low[1:], high[1:], fc="#d8dfe4", label="Pairs held out")
            ax.fill_between([x[0] - 0.4, x[0] + 0.4], low[0], high[0], fc="#d8dfe4")
            ax.axhline(50, lw=0.8, c=gray, ls="--", zorder=2)
            for k, (task, name) in enumerate(names.items()):
                v = sub[(sub.subset == "fit") & (sub.design == task)].sort_values("epoch")
                np.testing.assert_array_equal(v.epoch.to_numpy(), passes)
                off = (0, 0.265, -0.265)[k]
                c = [green, lav, blue][k]
                ax.plot(x[1:] + off, v.rate.values[1:], lw=0.93, c=c, zorder=3)
                ax.plot(x + off, v.rate.values, ls="none", label=name, c=c, marker=["o", "s", "^"][k],
                        markersize=3.5, markeredgecolor="white", markeredgewidth=0.45, zorder=4)
            ax.set(ylim=(32, 102), xlim=(-1.94, 6.56), xticks=x, xticklabels=passes,
                   yticks=[40, 50, 60, 70, 80, 90, 100], xlabel="Epochs")
            if j == 0:
                ax.set_ylabel("Pairs favouring the\ntrained setting (%)")
        fig.subplots_adjust(wspace=0.16)
        h, lab = axes[-1].get_legend_handles_labels()
        fig.legend([h[i] for i in [2, 3, 1, 0]], [lab[i] for i in [2, 3, 1, 0]], loc="lower center",
                   bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=4, fontsize=7.8)
        fig.savefig(FIG / "learning.pdf", bbox_inches="tight", pad_inches=0.028, metadata=fs.PDF_META)
        plt.close(fig)


def forward():
    """Figure 2. The benefit of the second setting on the two random groups of training dates and on later dates."""
    d = pd.read_csv(DATA / "application.csv")
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.15), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True)
    ys = {"sense": [7.0, 6.0, 4.5], "uci": [2.6, 1.6, 0.1]}
    labels = {
        "issue": ["trained at 16:30", "trained at midnight", "later dates"],
        "scale": ["trained on single readings", "trained on repeated readings", "later dates"],
    }
    titles = ["Update at midnight", "Repeat each reading: no new information"]
    for j, key in enumerate(["issue", "scale"]):
        ax = axes[j]
        heading(ax, "ab"[j], titles[j])
        ax.axvline(0, color=INK, lw=0.6, zorder=1)
        ax.axhline(4.0, color=FAINT, lw=0.6, zorder=0)
        ticks, ticklabels = [], []
        for src in ["sense", "uci"]:
            (v,) = d[(d.epoch == 16) & (d.regime == "fixed") & (d.design == key) & (d.data == src)].itertuples()
            np.testing.assert_allclose(100 * (1 - v.laterB / v.laterA), v.gain)
            vals = [100 * (1 - v.ab / v.aa), 100 * (1 - v.bb / v.ba), v.gain]
            for i, (y, p) in enumerate(zip(ys[src], vals)):
                if i < 2:
                    c = EARLY if i == 0 else MIDNIGHT
                    ax.plot([0, p], [y, y], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
                    ax.plot(p, y, "o", ms=4.2, color=c, mec=c, zorder=3)
                else:
                    ax.plot([v.gain14_lo, v.gain14_hi], [y, y], color=INK, lw=1.0, zorder=2)
                    ax.plot(p, y, "D", ms=4.2, mfc="white", mec=INK, mew=0.8, zorder=3)
                ticks.append(y)
                ticklabels.append(labels[key][i])
            ax.text(-0.02, max(ys[src]) + 0.9, ds[src], transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=LABEL)
        ax.set(yticks=ticks, yticklabels=ticklabels, ylim=(-0.6, 8.3), xlim=(-50, 46),
               xticks=[-40, -20, 0, 20, 40], xlabel="Reduction in CRPS (%)")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    save(fig, "forward")


def strength():
    """Figure 11. Pairs favouring the trained setting under five readouts; medians as short bars."""
    z = pd.read_csv(DATA / "scores.csv")
    z = z[(z.model != "ttm") & (z.epoch == 16) & (z.regime == "fixed") & (z.subset == "fit")]
    assert len(z) == 18
    fig = fs.figure(WIDTHS["readout"], 1.85)
    ax = fig.add_subplot()
    rng = np.random.default_rng(744)
    reference(ax, 50, axis="x")
    for i, key in enumerate(["width", "format0", "format1", "ma", "rate"]):
        x = z[key].values
        ax.scatter(x, i + rng.uniform(-0.16, 0.16, len(x)), c=GREY, s=8, alpha=0.8, lw=0, zorder=2)
        ax.plot([np.median(x)] * 2, [i - 0.3, i + 0.3], c=INK, lw=1.3, zorder=3)
    ax.set(
        yticks=range(5),
        yticklabels=["interval width", "first setting only", "second setting only", "both settings, MAE",
                     "both settings, CRPS"],
        xlim=(36, 101),
        xticks=[40, 50, 60, 70, 80, 90, 100],
        xlabel="Pairs favouring the trained setting (%)",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "readout")


def mix():
    """Issue time results and all four repetitions from unrounded scores."""
    v = pd.read_csv(DATA / "mix.csv").query("epoch==16")
    repeat = pd.read_csv(DATA / "study_repeat.csv").query("epoch==16")
    t, h = "#864517", "#036B71"
    fig = plt.figure(figsize=(TEXT_WIDTH, 3.04))
    ax = fig.subplots(2, 3, gridspec_kw={"width_ratios": [1.25, 1.05, 0.94]})
    fig.subplots_adjust(left=0.079, right=0.982, bottom=0.15, top=0.81, hspace=0.32, wspace=0.31)
    for i, (src, title) in enumerate([("sense", "SENSE"), ("uci", "Portugal")]):
        a, b, c = ax[i]
        f = v.query("data==@src").sort_values("share")
        s = f.share.to_numpy()
        assert list(s) == [10, 30, 50, 70, 90]
        np.testing.assert_allclose(f.withheld - f.reused, f.distortion)
        for q in (a, b):
            reference(q, 0)
            q.axvspan(65, 75, fc=FAINT, zorder=0)
            q.set(xticks=s, xlim=(4, 96))
            if i:
                q.set_xlabel("Training share at 16:30 (%)")
            else:
                q.tick_params(labelbottom=False)
        for k, col, mark, offset in [("reused", t, "s", -1.6), ("withheld", h, "o", 1.6)]:
            y = f[k].to_numpy()
            a.errorbar(
                s + offset,
                y,
                [y - f[k + "14_lo"], f[k + "14_hi"] - y],
                fmt=mark + "-",
                c=col,
                lw=0.95,
                ms=3.5,
                elinewidth=0.8,
            )
        a.set(ylim=(-38, 34), yticks=[-30, -15, 0, 15, 30])
        a.set_ylabel(title, weight="bold")
        b.set(ylim=(-22, 38), yticks=[-20, 0, 20])
        b.plot(s, f["shift"], lw=1, c=INK)
        b.errorbar(
            s,
            f.distortion,
            [f.distortion - f.distortion14_lo, f.distortion14_hi - f.distortion],
            fmt="o",
            mfc="white",
            mec=INK,
            ms=3.7,
            elinewidth=0.85,
            ecolor=INK,
        )
        rr = repeat.query("data==@src").sort_values("rep")
        np.testing.assert_allclose(
            rr.iloc[0][["reused", "withheld"]].astype(float),
            f[f.share == 70][["reused", "withheld"]].values[0],
        )
        assert len(rr) == 4
        reference(c, 0, axis="x")
        c.hlines(rr.rep, rr.reused, rr.withheld, color=LIGHT, lw=1)
        c.plot(rr.reused, rr.rep, "s", c=t, ms=4.2)
        c.plot(rr.withheld, rr.rep, "o", c=h, ms=4.2)
        c.set(
            yticks=[0, 1, 2, 3],
            yticklabels=["1", "2", "3", "4"],
            ylim=(3.45, -0.45),
            xlim=(-8.7, 8.7),
            xticks=[-8, -4, 0, 4, 8],
        )
        if i:
            c.set_xlabel("Benefit at 70% (%)")
        else:
            c.tick_params(labelbottom=False)
        for j, q in enumerate([a, b, c]):
            if i == 0:
                heading(
                    q, "abc"[j], ["Benefit of midnight (%)", "Gap (points)", "Four runs at 70%"][j]
                )
    keys = [
        Line2D([], [], color=t, marker="s", ms=4, lw=0.9, label="Training dates"),
        Line2D([], [], color=h, marker="o", ms=4, lw=0.9, label="Same dates held out"),
        Line2D([], [], color=INK, marker="o", mfc="white", ms=4, lw=0, label="Measured gap"),
        Line2D([], [], color=INK, lw=1, label="Predicted gap"),
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.53, 1.012),
        columnspacing=1.3,
        handletextpad=0.45,
    )
    save(fig, "mix")


def sites():
    """Figure 6. Series with a positive gap, out of all series; the axis ends at the number of series."""
    v = pd.read_csv(DATA / "site_counts.csv")
    fig = fs.figure(WIDTHS["sites"], 1.35)
    axes = fig.subplots(1, 2, sharey=True)
    for k, (ax, (source, label)) in enumerate(zip(axes, [("sense", "SENSE"), ("uci", "Portugal")])):
        s = v[v.data == source].sort_values("share")
        np.testing.assert_array_equal(s.share, [70, 90])
        assert (s.understates + s.overstates + s.ties == s.series).all()
        assert (s.ties == 0).all() and s.series.nunique() == 1
        n = int(s.series.iloc[0])
        heading(ax, "ab"[k], label)
        for y, row in zip([1, 0], s.itertuples()):
            ax.barh(y, n, height=0.6, color=FAINT, lw=0)
            ax.barh(y, row.understates, height=0.6, color=BOLT_TIME, lw=0)
        ax.set(xlim=(0, n), ylim=(-0.5, 1.5), xticks=[0, 20, 40, 60, n], yticks=[1, 0],
               yticklabels=["70% at 16:30", "90% at 16:30"])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("Series with a positive gap (count)", fontsize=LABEL)
    save(fig, "sites")


def training_schedules():
    """Figure 8. Changes between schedules, paired on the same held out dates."""
    frame = pd.read_csv(DATA / "vary_fold.csv")
    order = [
        ("undiluted_minus_variable_alone", "vary inputs, same dates"),
        ("fixed_minus_variable", "vary inputs, extra dates"),
        ("undiluted_minus_fixed", "add dates, fixed inputs"),
        ("variable_alone_minus_variable", "add dates, variable inputs"),
        ("interaction", "difference of first two rows"),
    ]
    block = frame[frame.epoch.eq(16) & frame.regime.isin([q for q, s in order])]
    assert len(block) == 10
    lo = 5 * np.floor(min(0, block.distortion14_lo.min()) / 5)
    hi = 5 * np.ceil(max(0, block.distortion14_hi.max()) / 5)
    ys = [5, 4, 2.8, 1.8, 0.5]
    fig = fs.figure(TEXT_WIDTH, 1.75)
    axes = fig.subplots(1, 2, sharey=True)
    for k, (ax, (source, label)) in enumerate(zip(axes, [("sense", "SENSE"), ("uci", "Portugal")])):
        heading(ax, "ab"[k], label)
        sub = block[block.data.eq(source)].set_index("regime")
        reference(ax, 0, axis="x")
        for (key, _), y in zip(order, ys):
            r = sub.loc[key]
            ax.plot([r.distortion14_lo, r.distortion14_hi], [y, y], color=INK, lw=1.0, zorder=2)
            ax.plot(r.distortion, y, "D", ms=4.2, mfc="white", mec=INK, mew=0.8, zorder=3)
        ax.set(xlim=(lo - 0.45, hi + 0.45), ylim=(-0.1, 5.5), xticks=np.arange(lo, hi + 0.1, 5), yticks=ys,
               yticklabels=[s for _, s in order])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("Reduction in the gap (percentage points)", fontsize=LABEL)
    save(fig, "schedules")


def repeats():
    """Figure 7. Every fit rather than an interval estimated from a few repeats."""
    pred = pd.read_csv(DATA / "study_seeds.csv")
    obs = pd.read_csv(DATA / "study_repeat.csv")
    pred = pred[pred.share.eq(70)]
    groups = [
        ("original", "predicted, original assignments", dict(marker="o", mfc="none", mec=INK, mew=0.7)),
        ("fresh", "predicted, new assignments", dict(marker="s", mfc="none", mec=GREY, mew=0.7)),
        ("observed", "measured in five groups", dict(marker="o", mfc=BOLT_TIME, mec=BOLT_TIME, mew=0)),
    ]
    fig = fs.figure(TEXT_WIDTH, 2.2)
    axes = fig.subplots(1, 2, sharey=True)
    for k, (ax, (source, label)) in enumerate(zip(axes, [("sense", "SENSE"), ("uci", "Portugal")])):
        heading(ax, "ab"[k], label)
        reference(ax, 0)
        for ix, (amount, name, style) in enumerate(groups):
            if amount == "observed":
                rows = obs[obs.data.eq(source)]
            else:
                rows = pred[pred.data.eq(source) & (pred.condition.eq("fresh") == (amount == "fresh"))]
            n = 3 if amount == "fresh" else 4
            assert len(rows) == n * 5
            values = rows.pivot(index="epoch", columns="rep", values="distortion" if amount == "observed" else "shift")
            np.testing.assert_array_equal(values.index, [1, 2, 4, 8, 16])
            x = np.arange(5) + (ix - 1) * 0.24
            for j in range(n):
                ax.plot(x + (j - 0.5 * (n - 1)) * 0.05, values.to_numpy()[:, j], ls="none", ms=3.8, zorder=3,
                        label=name if j == 0 else None, **style)
        ax.set(xlim=(-0.5, 4.5), xticks=np.arange(5), xticklabels=[1, 2, 4, 8, 16], xlabel="Epochs")
    axes[0].set_ylabel("Gap (percentage points)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, "repeats")


if __name__ == "__main__":
    mix()
    design()
    gap_comparison()
    walk()
    strength()
    forward()
    sites()
    training_schedules()
    repeats()
