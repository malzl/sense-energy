"""Generate three vector figures and the quantitative tables in the research review."""

from collect import collect, row, check, J, ROOT, TASKS
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

navy = "#183348"
teal = "#00776D"
orange = "#B84B19"
grey = "#516779"
blue = "#285DA4"
wash = "#e6efee"
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelcolor": navy,
        "xtick.color": grey,
        "ytick.color": grey,
        "text.color": navy,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.spines.left": False,
        "axes.edgecolor": "#cbd7dc",
        "axes.axisbelow": True,
        "grid.color": "#e2e8eb",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def save(fig, file):
    fig.savefig(ROOT / (file + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def tiny():
    x = np.array([[2, 7, 2, 4, 6, 8, 10], [7, 2, 7, 8, 10, 9, 8]])
    y = x.copy()
    y[:, 1] = y[::-1, 1]
    assert np.array_equal(np.sort(x, 0), np.sort(y, 0))
    assert np.array_equal(np.maximum(x, 8), np.maximum(y, 8))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.97), gridspec_kw={"wspace": 0.16})
    for k, (ax, v, title) in enumerate(
        zip(axes, [x, y], ["Original trajectories", "After one exchange"])
    ):
        ax.set(xlim=(0.76, 7.24), ylim=(0.7, 11.0), xticks=range(1, 8), yticks=[2, 4, 6, 8, 10])
        ax.grid(axis="y")
        ax.axhspan(8, 11, color=wash, zorder=0)
        ax.axhline(8, color=teal, ls=":", lw=1)
        ax.axvspan(1.81, 2.19, color="#f7e9d8", zorder=0)
        for q, col, m in zip(v, [blue, orange], ["o", "s"]):
            ax.plot(np.arange(1, 8), q, color=col, marker=m, ms=4, lw=1.6)
        ax.set_title(
            ("a    " if k == 0 else "b    ") + title,
            fontsize=9.6,
            fontweight="bold",
            loc="left",
            pad=6,
        )
        ax.set_xlabel("Period", labelpad=3)
    axes[0].set_ylabel("Demand (MW)", labelpad=5)
    save(fig, "swap")


def summary(data):
    audit = pd.read_csv(J / "preserved/budget_audit.csv")
    assert (
        audit.combinations.sum() == 225809136
        and audit.changed.sum() == 0
        and audit.maximum_error.max() == 0
    )
    values = []
    for _, v in data.iterrows():
        p = pd.read_csv(J / "schedules" / f"{v.task}_chronos_scores.csv")
        s = row(p, "budget")
        r = row(p, "budget", "free")
        t = audit[audit.task == v.task].iloc[0]
        check(s["mean"], t.ramp_crps)
        before = v.history
        scalar = s["mean"] / (v.protected / (1 - v.scalar_skill / 100))
        joint = s["mean"] / (v.protected / (1 - v.joint_skill / 100))
        q = pd.read_csv(J / "preserved" / f"{v.task}_budget_provision.csv")
        c = row(q, "budget", metric="short_90")
        values.append(
            dict(
                task=v.task,
                label=v.label,
                series=v.series,
                weeks=v.N,
                better=s.negative,
                history=before,
                budget=s["mean"],
                diff=s["diff"],
                lo=s.low,
                hi=s.high,
                skill=s.skill,
                joint_skill=100 * (1 - joint),
                scalar_skill=100 * (1 - scalar),
                free_skill=r.skill,
                free_lo=r.low,
                free_hi=r.high,
                loss90_skill=t.loss90_skill,
                loss90_low=t.loss90_low,
                loss90_high=t.loss90_high,
                short90_before=c.ref_mean,
                short90_after=c["mean"],
            )
        )
    d = pd.DataFrame(values)
    d.to_csv(ROOT / "budget.csv", index=False)
    assert d.better.sum() == 47 and (d.hi < 0).sum() == 6
    f = []
    for i, r in d.iterrows():
        if i == 5:
            f.append(r"\midrule")
        f.append(
            f"{r.label} & {int(r.series)} & {int(r.weeks):,} & {r.history:.3f} & {r.budget:.3f} & {r.skill:.1f} & $[{r.lo:.3f}, {r.hi:.3f}]$"
            + r" \\"
        )
    (ROOT / "panel_rows.tex").write_text("\n".join(f) + "\n")
    return d


def effects(data, d):
    fig, (l, r) = plt.subplots(
        1, 2, figsize=(7.18, 2.92), width_ratios=[1.28, 1], gridspec_kw={"wspace": 0.12}
    )
    y = np.arange(7)[::-1].astype(float)
    y[:5] += 0.26
    for ax in (l, r):
        ax.set(ylim=(-0.5, 6.85), yticks=y)
        ax.set_yticklabels(d.label if ax == l else [])
        ax.grid(axis="x")
        ax.axhline(1.62, color="#c1cdd3", lw=0.8)
        ax.axvline(0, color=navy, lw=0.7)
        ax.tick_params(pad=5)
    for dx, vals, col, m in [(0.15, d.skill, teal, "o"), (-0.15, data.free_skill, orange, "s")]:
        l.scatter(vals, y + dx, s=24, color=col, marker=m, zorder=3)
    l.set(xlim=(-2, 53), xticks=np.arange(0, 51, 10))
    l.set_title("a   Reduction in ramp CRPS (%)", loc="left", fontsize=9.6, weight="bold", pad=7)
    r.set(xlim=(-2, 62), xticks=np.arange(0, 61, 15))
    r.set_title("b   Schedules changed (%)", loc="left", fontsize=9.6, weight="bold", pad=7)
    r.scatter(np.zeros(7), y + 0.15, s=24, color=teal, marker="o", zorder=3)
    r.scatter(data.changed, y - 0.15, s=24, color=orange, marker="s", zorder=3)
    legend = [
        Line2D([], [], linestyle="none", marker=m, color=c, ms=5, label=t)
        for m, c, t in [
            ("o", teal, "Power and energy limits"),
            ("s", orange, "Unrestricted reordering"),
        ]
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.096),
        frameon=False,
        ncol=2,
        handletextpad=0.1,
    )
    save(fig, "public")


def sensitivity(d):
    soft = pd.read_csv(J / "soft/medians.csv").query('group=="all"').set_index("method")
    order = ["free", "score_5", "score_25", "distance_100", "protected"]
    names = [
        "Unrestricted",
        "Peak score × 5",
        "Peak score × 25",
        "CDF distance × 100",
        "Power limit",
        "Power and energy limits",
    ]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.22), gridspec_kw={"wspace": 0.22})
    for i, (ax, v, extra, xlim, ticks, title) in enumerate(
        zip(
            axs,
            ["ramp_history_skill", "peak_history_skill", "changed"],
            [d.skill.median(), 0, 0],
            [(-4, 39), (-4.4, 2.7), (-6, 58)],
            [[0, 10, 20, 30], [-4, -2, 0, 2], [0, 20, 40]],
            ["Ramp CRPS", "Peak CRPS", "Schedule changes"],
        )
    ):
        data = np.r_[soft.loc[order, v], extra]
        y = np.arange(6)[::-1]
        ax.set(xlim=xlim, ylim=(-0.55, 5.55), xticks=ticks, yticks=y)
        ax.tick_params(pad=4)
        ax.set_yticklabels(names if not i else [])
        ax.grid(axis="x")
        ax.axvline(0, lw=0.8, color=navy)
        ax.axhspan(-0.55, 1.48, color=wash, zorder=-2)
        ax.axhline(1.48, color="#c1cdd3", lw=0.65)
        for j, (a, b) in enumerate(zip(data, y)):
            col = teal if j >= 4 else orange
            ax.plot([0, a], [b, b], color=col, alpha=0.72, lw=1.5)
            ax.scatter(a, b, s=25, color=col, marker="o" if j >= 4 else "s", zorder=2)
        ax.set_xlabel("Reduction (%)" if i < 2 else "Share (%)")
        ax.set_title(title, fontsize=9.5, weight="bold", pad=6)
    save(fig, "penalties")


if __name__ == "__main__":
    data = collect()
    d = summary(data)
    print(
        d[
            [
                "label",
                "skill",
                "joint_skill",
                "scalar_skill",
                "free_skill",
                "loss90_skill",
                "short90_after",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        d[["skill", "joint_skill", "scalar_skill", "free_skill", "loss90_skill"]].median().round(3)
    )
    tiny()
    effects(data, d)
    sensitivity(d)
