"""Anonymous figures from aggregate results. No series are read."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import os

HOME = Path(__file__).resolve().parents[4]
DATA = Path(os.environ.get("AUDIT_TABLES", HOME / "results/experiments/icml_comparison/recall"))
FIG = Path(os.environ.get("AUDIT_FIGURES", HOME / "results/papers/icml_forecast_audit/figures"))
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
    word(3.88, 2.06, "b   One random choice for each pair", 8.8, fontweight="bold")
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
    for x, s in [(1.225, "History (7 d)"), (2.20, "Gap (7.5 h)"), (3.095, "Target (24 h)")]:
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
    word(3.88, 0.235, "Train on one row. Score both rows.", 7.9)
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
        xlabel=r"Score contrast threshold $t$ (% of mean demand)",
        ylabel="Net count of pairs",
    )
    save(fig, "distance")


ds = {"uci": "Portugal", "noaa": "US temperature", "sense": "SENSE"}
names = {"scale": "Time step", "history": "History length", "issue": "Issue time"}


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
        m = (
            sub[sub.subset == "reserved"]
            .pivot(index="epoch", columns="design", values="rate")
            .sort_index()
        )
        np.testing.assert_array_equal(m.index.to_numpy(), passes)
        low, high = m.min(axis=1).to_numpy(), m.max(axis=1).to_numpy()
        ax.fill_between(x[1:], low[1:], high[1:], fc="#d8dfe4", label="Withheld pairs")
        ax.fill_between([x[0] - 0.4, x[0] + 0.4], low[0], high[0], fc="#d8dfe4")
        ax.axhline(50, lw=0.8, c=gray, ls="--", zorder=2)
        for k, (task, name) in enumerate(names.items()):
            v = sub[(sub.subset == "fit") & (sub.design == task)].sort_values("epoch")
            np.testing.assert_array_equal(v.epoch.to_numpy(), passes)
            # Keep log intervals exact within each series. Separate symbols
            # horizontally by a constant offset when recovery rates coincide.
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
            ax.set_ylabel("Assignments recovered (%)")
        ax.grid(axis="y", color="#e5ebee", lw=0.45, zorder=-2)
    fig.subplots_adjust(wspace=0.16)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(
        [h[i] for i in [3, 1, 2, 0]],
        [l[i] for i in [3, 1, 2, 0]],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.285),
        frameon=False,
        ncol=4,
        fontsize=7.8,
    )
    save(fig, "learning")


def forward():
    d = pd.read_csv(DATA / "application.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.1))
    for j, key in enumerate(["issue", "scale"]):
        ax = axes[j]
        title(ax, ["a   Update at midnight", "b   Repeat the same readings"][j])
        ax.axvline(0, c=gray, lw=0.8)
        ax.axhline(2.5, c="#bac6ce", lw=0.6)
        for k, src in enumerate(["sense", "uci"]):
            v = d[
                (d.epoch == 16) & (d.regime == "fixed") & (d.design == key) & (d.data == src)
            ].iloc[0]
            vals = [100 * (1 - v.ab / v.aa), 100 * (1 - v.bb / v.ba), v.gain]
            for i, (p, c) in enumerate(zip(vals, [rust, blue, green])):
                y = 5 - (k * 3 + i)
                ax.hlines(y, 0, p, lw=2.1, color=c, alpha=0.64)
                if i == 2:
                    ax.hlines(y, v.gain14_lo, v.gain14_hi, color=navy, lw=1.1, zorder=3)
                ax.scatter(p, y, s=19, c=c, edgecolor="white", linewidth=0.45, zorder=4)
                t = v.gain14_hi if i == 2 else p
                ax.text(
                    t + (2 if t >= 0 else -2),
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
            else ["Trained on direct", "Trained on repeats", "Later dates"]
        )
        ax.set(
            yticks=np.arange(5, -1, -1),
            yticklabels=l + l,
            ylim=(-0.53, 6.1),
            xlim=(-67, 57),
            xticks=[-40, -20, 0, 20, 40],
            xlabel="Reduction in CRPS (%)",
        )
        ax.set_yticks([5, 4, 3, 2, 1, 0])
        ax.yaxis.set_ticks_position("none")
        ax.spines["left"].set_visible(False)
        for yy, s in [(5.8, "SENSE"), (2.75, "Portugal")]:
            ax.text(
                -66,
                yy,
                s,
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
            )
    fig.subplots_adjust(wspace=0.57)
    save(fig, "forward")


def strength():
    z = pd.read_csv(DATA / "scores.csv")
    z = z[(z.model != "ttm") & (z.epoch == 16) & (z.regime == "fixed") & (z.subset == "fit")]
    assert len(z) == 18
    fig, ax = plt.subplots(figsize=(3.18, 1.72))
    rng = np.random.default_rng(744)
    ax.axvline(50, color=gray, lw=0.8, ls="--")
    for i, (key, name) in enumerate(
        zip(
            ["width", "format0", "format1", "ma", "rate"],
            [
                "Interval width",
                "First task only",
                "Second task only",
                "Both tasks, MAE",
                "Both tasks, CRPS",
            ],
        )
    ):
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
            "First task only",
            "Second task only",
            "Both tasks, MAE",
            "Both tasks, CRPS",
        ],
        xlim=(36, 101),
        xticks=[40, 50, 60, 70, 80, 90, 100],
        xlabel="Assignments recovered (%)",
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
        ax.plot(x, prediction(x), c=rust, lw=1.55, label="Predicted from one balanced fit")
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
            label="Measured by withholding the same dates",
            zorder=4,
        )
        ax.set(
            xlim=(4, 96),
            xticks=shares,
            ylim=(-24, 38),
            yticks=[-20, -10, 0, 10, 20, 30],
            xlabel="Training examples issued at 16:30 (%)",
        )
    axes[0].set_ylabel("Distortion (percentage points)")
    fig.subplots_adjust(wspace=0.14)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        fontsize=7.1,
        frameon=False,
        bbox_to_anchor=(0.5, -0.115),
    )
    save(fig, "mix")


def sites():
    v = pd.read_csv(DATA / "site_counts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.22), sharey=True)
    for ax, (source, label) in zip(
        axes, [("sense", "a   Clinical sites in England"), ("uci", "b   Customers in Portugal")]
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
        "Series where reuse understates the benefit of the midnight update (%)",
        x=0.485, y=-0.222, fontsize=8,
    )
    fig.subplots_adjust(wspace=0.16)
    save(fig, "sites")


if __name__ == "__main__":
    mix()
    design()
    learning()
    walk()
    strength()
    forward()
    sites()
