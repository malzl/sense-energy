"""Anonymous figures from aggregate results. No series are read."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import os

HOME = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AUDIT_TABLES", HOME / "tables"))
FIG = Path(os.environ.get("AUDIT_FIGURES", HOME / "figures"))
FIG.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "axes.labelpad": 3,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.edgecolor": "#647988",
        "axes.labelcolor": "#203447",
        "text.color": "#122938",
        "xtick.color": "#263b4a",
        "ytick.color": "#263b4a",
    }
)
navy = "#142f4b"
blue = "#196eaa"
green = "#008878"
rust = "#cf5527"
gray = "#697988"
lav = "#8a5496"


def save(fig, key):
    fig.savefig(
        FIG / (key + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.028,
        metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def title(ax, txt):
    ax.set_title(txt, loc="left", fontsize=8.5, fontweight="bold", pad=7)


def design():
    fig, ax = plt.subplots(figsize=(6.76, 1.97))
    ax.set(xlim=(0, 7), ylim=(0, 2.18))
    ax.axis("off")

    def word(x, y, s, size=8, c=navy, **kw):
        ax.text(x, y, s, fontsize=size, color=c, va="center", **kw)

    word(0.0, 2.06, "a   Two forecasts for the same day", 8.8, fontweight="bold")
    word(3.88, 2.06, "b   Issue times assigned at random", 8.8, fontweight="bold")
    for num, (name, co) in enumerate([("16:30", rust), ("00:00", blue)]):
        y = 1.28 - num * 0.52
        word(0.0, y, name, 8.3, co, fontweight="bold")
        for k in range(7):
            ax.add_patch(Rectangle((0.59 + 0.184 * k, y - 0.159), 0.167, 0.318, fc="#b4c6cf"))
        ax.add_patch(
            Rectangle(
                (1.888, y - 0.159),
                0.629,
                0.318,
                fc=blue if num else "white",
                ec="none" if num else gray,
                lw=0.7,
                ls="--",
            )
        )
        for k in range(4):
            ax.add_patch(Rectangle((2.546 + 0.262 * k, y - 0.159), 0.245, 0.318, fc="#c2e6df"))
    for x, s in [(1.225, "History (7 d)"), (2.20, "Next 7.5 h"), (3.095, "Target (24 h)")]:
        word(x, 1.72, s, 7.15, ha="center")
    word(0.0, 0.235, "The update adds 15 readings before midnight.", 7.9)
    ax.axvline(3.645, 0.03, 0.87, c="#cdd7db", lw=0.8)
    for x, s in [(5.33, "First date"), (6.43, "14 days later")]:
        word(x, 1.72, s, 7.6, ha="center")
    for i, desc in enumerate(["Heads", "Tails"]):
        y = 1.28 - i * 0.52
        word(3.88, y, desc, fontweight="bold")
        for j, x in enumerate([5.33, 6.43]):
            k = i ^ j
            col = blue if k else rust
            ax.add_patch(Rectangle((x - 0.51, y - 0.177), 1.02, 0.354, fc=col, lw=0))
            word(x, y, ["16:30", "00:00"][k], 8, "white", ha="center", fontweight="bold")
    word(3.88, 0.235, "We scored both forecasts on both dates.", 7.9)
    save(fig, "design")


def walk():
    f = pd.read_csv(DATA / "example.csv")
    x = f.threshold.values
    y = (f.above - f.below).values
    h = f.c.iloc[0]
    fig, ax = plt.subplots(figsize=(3.17, 1.85))
    ax.fill_between(x, h, y, where=y >= h, step="post", color="#b4e1d8")
    ax.step(x, y, where="post", lw=1.45, c=green)
    ax.axhline(h, color=navy, lw=1, ls="--")
    ax.text(5.47, h + 45, "Cutoff  " + str(h), fontsize=7.6, color=navy)
    a = pd.read_csv(DATA / "scores.csv")
    (row,) = a.query(
        "data == 'sense' and design == 'scale' and model == 'tiny' and "
        "epoch == 16 and regime == 'fixed' and subset == 'fit'"
    ).itertuples()
    assert row.c == h and row.k == f.above.iloc[0] and row.n == f.above.iloc[0] + f.below.iloc[0]
    # The plotted steps are sampled at 0.05. Use the integral over the original
    # breakpoints for the annotation, not an integral of the sampled curve.
    ax.text(1.02, 196, "Area", fontsize=7.5, color=navy, ha="center", va="center")
    ax.annotate(
        rf"$R_c(X)=\mathrm{{Area}}/{row.n}={row.cert:.2f}$",
        xy=(1.34, 230),
        xytext=(3.02, 394),
        fontsize=8.2,
        color=navy,
        arrowprops=dict(arrowstyle="->", color=navy, lw=0.8),
    )
    ax.set(
        xlim=(0, 8),
        ylim=(0, 570),
        xticks=[0, 2, 4, 6, 8],
        yticks=[0, 100, 200, 300, 400, 500],
        xlabel=r"Threshold $t$ (scaled CRPS)",
        ylabel="Net count of pairs",
    )
    save(fig, "distance")


ds = {"sense": "SENSE", "uci": "Portugal", "noaa": "US temperature"}
names = {"scale": "Time step", "history": "History length", "issue": "Issue time"}


def gap_comparison():
    from gap_comparison import load
    from matplotlib.lines import Line2D

    points = load(DATA)
    styles = [
        ("bolt_time", "Chronos-Bolt Tiny   Issue time", blue, "o"),
        ("bolt_history", "Chronos-Bolt Tiny   History length", green, "s"),
        ("c2_rate6", r"Chronos-2   Issue time, $10^{-6}$", lav, "D"),
        ("c2_rate5", r"Chronos-2   Issue time, $10^{-5}$", rust, "^"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.10, 3.19))
    fig.subplots_adjust(left=.086, right=.992, top=.889, bottom=.31, wspace=.23)
    for k, (ax, src, subtitle) in enumerate(zip(axes, [None, "sense", "uci"],
                ["a   All comparisons", "b   SENSE at 70%", "c   Portugal at 70%"])):
        title(ax, subtitle)
        a, b = (-21, 25) if k == 0 else (-1.25, 13.4)
        ticks = [-20, -10, 0, 10, 20] if k == 0 else [0, 3, 6, 9, 12]
        ax.set(xlim=(a, b), ylim=(a, b), xticks=ticks, yticks=ticks, aspect="equal")
        ax.set_axisbelow(True)
        ax.grid(lw=.42, color="#e2e8ec")
        ax.plot([a, b], [a, b], color="#5e707b", lw=1.0, ls=(0, (3, 2)), zorder=1)
        if k == 0:
            ax.axvline(0, color="#b1c2cb", lw=.65, zorder=.8)
            ax.axhline(0, color="#b1c2cb", lw=.65, zorder=.8)
            ax.set_ylabel("Measured gap (percentage points)", fontsize=8)
        for group, label, c, marker in styles:
            d = points[points.comparison == group]
            if src is None:
                ax.scatter(d.prediction, d.measured, s=12.8, marker=marker, c=c,
                           edgecolor="white", lw=.32, alpha=.83, zorder=3)
            else:
                d = d[(d.data == src) & (d.share == 70)].sort_values("epoch")
                assert d.epoch.tolist() == [1, 2, 4, 8, 16]
                ax.plot(d.prediction, d.measured, color=c, lw=.95, zorder=2, alpha=.68)
                ax.scatter(d.prediction, d.measured, s=[10, 14, 18, 24, 35], marker=marker,
                           c=c, edgecolor="white", lw=.45, zorder=3)
    fig.text(.539, .183, "Predicted gap (percentage points)", ha="center", fontsize=8)
    handles = [Line2D([], [], marker=m, ms=5.5, mec="white", mew=.4, lw=0, color=c, label=l)
               for _, l, c, m in styles]
    fig.legend(handles=handles, loc="lower center", ncol=2, handletextpad=.2,
               columnspacing=3, bbox_to_anchor=(.54,-.003), frameon=False, fontsize=7.6)
    save(fig, "gap_comparison")


def learning():
    d = pd.read_csv(DATA / "scores.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.07), sharey=True)
    passes = np.array([0, 1, 4, 16, 32, 64])
    # The initial model has a separate position to the left of the log scale.
    x = np.r_[-1.40, np.log2(passes[1:])]
    for j, (key, label) in enumerate(ds.items()):
        ax = axes[j]
        title(ax, "abc"[j] + "   " + label)
        sub = d[(d.model == "tiny") & (d.regime == "fixed") & (d.data == key)]
        np.testing.assert_allclose(sub.rate, 100 * sub.k / sub.n)
        m = (
            sub[sub.subset == "reserved"]
            .pivot(index="epoch", columns="design", values="rate")
            .sort_index()
        )
        np.testing.assert_array_equal(m.index.to_numpy(), passes)
        low, high = m.min(axis=1).to_numpy(), m.max(axis=1).to_numpy()
        ax.fill_between(x[1:], low[1:], high[1:], fc="#d8dfe4", label="Pairs held out")
        ax.fill_between([x[0] - 0.4, x[0] + 0.4], low[0], high[0], fc="#d8dfe4")
        ax.axhline(50, lw=0.8, c=gray, ls="--", zorder=2)
        for k, (task, name) in enumerate(names.items()):
            v = sub[(sub.subset == "fit") & (sub.design == task)].sort_values("epoch")
            np.testing.assert_array_equal(v.epoch.to_numpy(), passes)
            # Keep log intervals exact within each series. Separate symbols
            # horizontally by a constant offset when percentages coincide.
            off = (0, 0.265, -0.265)[k]
            style = dict(
                c=[green, lav, blue][k],
                marker=["o", "s", "^"][k],
                markersize=[3.5, 3.35, 3.85][k],
                markeredgecolor="white",
                markeredgewidth=0.45,
                zorder=4,
            )
            ax.plot(
                x[1:] + off,
                v.rate.values[1:],
                lw=0.93,
                c=style["c"],
                zorder=3,
            )
            ax.plot(x + off, v.rate.values, ls="none", label=name, **style)
        # A break separates the untrained model from positive pass counts.
        ax.plot([-0.95, -0.45], [0, 0], transform=ax.get_xaxis_transform(),
                clip_on=False, lw=1.4, color="white", zorder=5)
        for tick in [-0.8, -0.6]:
            ax.plot([tick-0.085, tick+0.085], [-0.017, 0.017],
                    transform=ax.get_xaxis_transform(), clip_on=False,
                    lw=0.65, color=gray, zorder=6)
        ax.set(
            ylim=(32, 102),
            xlim=(-1.94, 6.56),
            xticks=x,
            xticklabels=passes,
            yticks=[40, 50, 60, 70, 80, 90, 100],
            xlabel="Training passes",
        )
        if j == 0:
            ax.set_ylabel("Pairs favouring the\ntrained setting (%)")
        ax.grid(axis="y", color="#e5ebee", lw=0.45, zorder=-2)
    fig.subplots_adjust(wspace=0.16)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(
        [h[i] for i in [2, 3, 1, 0]],
        [l[i] for i in [2, 3, 1, 0]],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        frameon=False,
        ncol=4,
        fontsize=7.8,
    )
    save(fig, "learning")


def forward():
    d = pd.read_csv(DATA / "application.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.1))
    for j, key in enumerate(["issue", "scale"]):
        ax = axes[j]
        title(ax, ["a   Update at midnight", "b   Repeat each reading three times"][j])
        ax.axvline(0, c=gray, lw=0.8)
        ax.axhline(4.5, c="#bac6ce", lw=0.6)
        for k, src in enumerate(["sense", "uci"]):
            (v,) = d[
                (d.epoch == 16) & (d.regime == "fixed") & (d.design == key) & (d.data == src)
            ].itertuples()
            np.testing.assert_allclose(100 * (1 - v.laterB / v.laterA), v.gain)
            vals = [100 * (1 - v.ab / v.aa), 100 * (1 - v.bb / v.ba), v.gain]
            for i, (p, c) in enumerate(zip(vals, [rust, blue, green])):
                y = 7 - (k * 4 + i)
                ax.hlines(y, 0, p, lw=2.1, color=c, alpha=0.64)
                if i == 2:
                    ax.hlines(y, v.gain14_lo, v.gain14_hi, color=navy, lw=1.1, zorder=3)
                ax.scatter(p, y, s=19, c=c, edgecolor="white", linewidth=0.45, zorder=4)
                t = v.gain14_hi if i == 2 else p
                ax.text(
                    t + (3.8 if t >= 0 else -3.8),
                    y,
                    f"{p:.1f}".replace("-", "−"),
                    ha="right" if t < 0 else "left",
                    va="center",
                    color=c,
                    fontsize=7.1,
                )
        l = (
            ["Trained at 16:30", "Trained at 00:00", "Later dates"]
            if j == 0
            else ["Trained on single readings", "Trained on repeated readings", "Later dates"]
        )
        ax.set(
            yticks=[7, 6, 5, 3, 2, 1],
            yticklabels=l + l,
            ylim=(0.32, 8.32),
            xlim=(-71, 57),
            xticks=[-40, -20, 0, 20, 40],
            xlabel="Reduction in CRPS (%)",
        )
        ax.yaxis.set_ticks_position("none")
        ax.spines["left"].set_visible(False)
        for yy, s in [(8, "SENSE"), (4, "Portugal")]:
            ax.text(
                -0.035,
                yy,
                s,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
            )
    fig.subplots_adjust(wspace=0.85)
    save(fig, "forward")


def strength():
    z = pd.read_csv(DATA / "scores.csv")
    z = z[(z.model != "ttm") & (z.epoch == 16) & (z.regime == "fixed") & (z.subset == "fit")]
    assert len(z) == 18
    fig, ax = plt.subplots(figsize=(3.18, 1.72))
    rng = np.random.default_rng(744)
    ax.axvline(50, color=gray, lw=0.8, ls="--")
    for i, key in enumerate(["width", "format0", "format1", "ma", "rate"]):
        x = z[key].values
        ax.scatter(
            x,
            i + rng.uniform(-0.165, 0.165, len(x)),
            c=blue if i == 4 else gray,
            s=9,
            alpha=0.79,
            lw=0,
        )
        ax.plot([np.median(x)] * 2, [i - 0.28, i + 0.28], c=navy, lw=1.4)
    ax.set(
        yticks=range(5),
        yticklabels=[
            "Interval width",
            "First setting only",
            "Second setting only",
            "Both settings, MAE",
            "Both settings, CRPS",
        ],
        xlim=(36, 101),
        xticks=[40, 50, 60, 70, 80, 90, 100],
        xlabel="Pairs favouring the trained setting (%)",
    )
    save(fig, "readout")


def mix():
    v = pd.read_csv(DATA / "mix.csv")
    v = v[v.epoch == 16]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.15), sharey=True)
    for k, (src, label) in enumerate([("sense", "a   SENSE"), ("uci", "b   Portugal")]):
        ax = axes[k]
        title(ax, label)
        t = v[v.data == src].sort_values("share")
        shares = t.share.to_numpy()
        levels = t.distortion.to_numpy()
        np.testing.assert_allclose(levels, t.withheld - t.reused, atol=1e-8)
        assert list(shares) == [10, 30, 50, 70, 90]
        x = np.linspace(10, 90, 201)
        first = t.iloc[0]
        cell = pd.read_csv(DATA / "application.csv")
        a = cell[
            (cell.data == src)
            & (cell.epoch == 16)
            & (cell.regime == "fixed")
            & (cell.design == "issue")
        ].iloc[0]

        def prediction(u):
            return first.balanced - 100 * (
                1 - (u * a.ab + (100 - u) * a.bb) / (u * a.aa + (100 - u) * a.ba)
            )

        np.testing.assert_allclose(prediction(shares), t["shift"], atol=1e-5)
        ax.axhline(0, color=gray, lw=0.75)
        ax.axvline(50, color="#d1dce4", lw=0.55, zorder=-2)
        ax.plot(x, prediction(x), c=rust, lw=1.55, label="Predicted from equal training shares")
        ax.errorbar(
            shares,
            levels,
            yerr=[levels - t.distortion14_lo.to_numpy(), t.distortion14_hi.to_numpy() - levels],
            fmt="o",
            ms=4.8,
            c=blue,
            elinewidth=1.1,
            mec="white",
            mew=0.7,
            capsize=2.8,
            label="Measured with the same dates held out",
            zorder=4,
        )
        ax.set(
            xlim=(4, 96),
            xticks=shares,
            ylim=(-24, 38),
            yticks=[-20, -10, 0, 10, 20, 30],
            xlabel="Training examples issued at 16:30 (%)",
        )
    axes[0].set_ylabel("Gap (percentage points)")
    fig.subplots_adjust(wspace=0.14)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        fontsize=7.1,
        frameon=False,
        bbox_to_anchor=(0.5, -0.063),
    )
    save(fig, "mix")


def sites():
    v = pd.read_csv(DATA / "site_counts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.22), sharey=True)
    for ax, (source, label) in zip(
        axes, [("sense", "a   SENSE"), ("uci", "b   Portugal")]
    ):
        s = v[v.data == source].sort_values("share")
        np.testing.assert_array_equal(s.share, [70, 90])
        assert (s.understates + s.overstates + s.ties == s.series).all()
        assert (s.ties == 0).all()
        title(ax, label)
        for y, row in zip([1, 0], s.itertuples()):
            percent = 100 * row.understates / row.series
            ax.barh(y, 100, height=0.62, color="#e2e9ed")
            ax.barh(y, percent, height=0.62, color=blue)
            ax.text(
                percent - 3, y, f"{row.understates} of {row.series}", color="white",
                ha="right", va="center", fontsize=7.6, fontweight="bold"
            )
        ax.set(
            xlim=(0, 100),
            ylim=(-0.56, 1.56),
            xticks=[0, 25, 50, 75, 100],
            yticks=[1, 0],
            yticklabels=["70% at 16:30", "90% at 16:30"],
        )
        ax.tick_params(axis="y", length=0)
    fig.supxlabel(
        "Series with a smaller benefit from the midnight update on training dates (%)",
        x=0.485, y=-0.222, fontsize=8,
    )
    fig.subplots_adjust(wspace=0.16)
    save(fig, "sites")



def training_schedules():
    """Compare changes between schedules, paired on the same held out dates."""
    frame=pd.read_csv(DATA/"vary_fold.csv")
    order=[
        ("undiluted_minus_variable_alone", "Vary inputs, same dates"),
        ("fixed_minus_variable", "Vary inputs, extra dates"),
        ("undiluted_minus_fixed","Add dates, fixed inputs"),
        ("variable_alone_minus_variable","Add dates, variable inputs"),
        ("interaction","Difference of first two rows"),
    ]
    block=frame[frame.epoch.eq(16)&frame.regime.isin([q for q,s in order])]
    assert len(block)==10
    lo=5*np.floor(min(0,block.distortion14_lo.min())/5)
    hi=5*np.ceil(max(0,block.distortion14_hi.max())/5)
    fig,axes=plt.subplots(1,2,figsize=(6.75,1.58),sharey=True)
    for ax, (source,label) in zip(axes, [("sense","a   SENSE"),("uci","b   Portugal")]):
        title(ax,label)
        sub=block[block.data.eq(source)].set_index("regime")
        ax.axvline(0,color=gray,lw=.8,ls="--",zorder=1)
        for i,((key,_),y) in enumerate(zip(order,[5,4,2.9,1.9,.65])):
            r=sub.loc[key]
            color=blue if i<2 else green if i<4 else navy
            ax.plot([r.distortion14_lo,r.distortion14_hi],[y,y],color=color,lw=1.35)
            ax.scatter(r.distortion,y,color=color,s=23,edgecolor="white",lw=.6,zorder=3)
        ax.set(xlim=(lo-.45,hi+.45),ylim=(.0,5.55),xticks=np.arange(lo,hi+.1,5),yticks=[5,4,2.9,1.9,.65],yticklabels=[label for k,label in order])
        ax.tick_params(axis="y",length=0,pad=5)
        ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=.30,right=.985,wspace=.16,bottom=.18)
    fig.supxlabel("Reduction in the gap (percentage points)",fontsize=8,x=.63,y=-.09)
    save(fig,"schedules")

def repeats():
    """Draw all fits rather than an interval estimated from a few repeats."""
    pred=pd.read_csv(DATA/"study_seeds.csv")
    obs=pd.read_csv(DATA/"study_repeat.csv")
    pred=pred[pred.share.eq(70)]
    fig,axes=plt.subplots(1,2,figsize=(6.75,2.05),sharey=True)
    for ax,(source,label) in zip(axes, [("sense","a   SENSE"),("uci","b   Portugal")]):
        title(ax,label)
        ax.axhline(0,color=gray,ls="--",lw=.75)
        for ix,(amount,name,color,marker) in enumerate([
            ("original","Original assignments",rust,"o"),
            ("fresh","New assignments",lav,"s"),
            ("observed","Measured in five groups",blue,"D"),
        ]):
            rows=obs[obs.data.eq(source)] if amount=="observed" else pred[pred.data.eq(source)&((pred.condition.eq("fresh"))==(amount=="fresh"))]
            n=3 if amount=="fresh" else 4
            assert len(rows)==n*5
            v=rows.pivot(index="epoch",columns="rep",values="distortion" if amount=="observed" else "shift")
            np.testing.assert_array_equal(v.index,[1,2,4,8,16])
            x=np.arange(5)+(ix-1)*.208
            for j in range(n):
                ax.scatter(x+(j-.5*(n-1))*.046,v.to_numpy()[:,j],s=13,marker=marker,color=color,edgecolor="white",linewidth=.38,zorder=3,label=name if j==0 else None)
        ax.set(xlim=(-.48,4.48),xticks=np.arange(5),xticklabels=[1,2,4,8,16],xlabel="Training passes")
        ax.yaxis.grid(color="#e1e9ed",lw=.45)
    axes[0].set_ylabel("Gap (percentage points)")
    fig.subplots_adjust(wspace=.12,left=.09,right=.985)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center", ncol=3,fontsize=7.6,frameon=False,bbox_to_anchor=(.50,-.22),handletextpad=.2)
    save(fig,"repeats")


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
