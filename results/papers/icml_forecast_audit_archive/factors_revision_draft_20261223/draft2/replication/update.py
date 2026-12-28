"""Reproduce the update comparison from aggregate forecast scores."""

import os
from pathlib import Path

import figure_style as fs
import pandas as pd

ROOT = Path(__file__).parent
T = ROOT / "tables"
DATA = {"sense": "SENSE", "uci": "Portugal"}


def fmt(x, digits=1):
    return "$" + f"{x:.{digits}f}" + "$"


def interval(x, a, b, digits=1):
    return fmt(x, digits) + " [" + fmt(a, digits) + ", " + fmt(b, digits) + "]"


def lines(rows):
    return "\n".join(" & ".join(r) + r"\\" for r in rows)


def chronology():
    z = pd.read_csv(T / "later_scores.csv").set_index(["data", "arm"])
    rows = []
    for src, label in DATA.items():
        for arm, name in [
            ("default", "AutoGluon schedule"),
            ("selected", "Early stopping"),
            ("intensive", "Fixed inputs, first fit"),
            ("repeat1", "Second fit"),
            ("repeat2", "Third fit"),
            ("repeat3", "Fourth fit"),
            ("undiluted", "Matched fixed inputs"),
            ("variable_alone", "Varied inputs"),
        ]:
            r = z.loc[(src, arm)]
            rows.append(
                [
                    label if arm == "default" else "",
                    name,
                    fmt(r.train_gain),
                    fmt(r.held_gain),
                    interval(r.later_gain, r.later_lo, r.later_hi),
                    str(int(r.sites_better)),
                ]
            )
    return lines(rows)


def intermediate():
    z = pd.read_csv(T / "intermediate.csv")
    b = pd.read_csv(ROOT / "practice/tables/bias_intermediate.csv").set_index(["data", "mode", "assigned"])
    rows = []
    for src, label in DATA.items():
        for mode, desc in [("issue_lead", "Forecast origin"), ("target_clock", "Midnight")]:
            for i, origin in [(1, "17:00"), (2, "20:00"), (12, "Both")]:
                r = z[(z.data == src) & (z["mode"] == mode) & (z.assigned == i)].iloc[0]
                rows.append(
                    [
                        label if i == 1 and mode == "issue_lead" else "",
                        desc if i == 1 else "",
                        origin,
                        fmt(r.train, 2),
                        fmt(r.held, 2),
                        interval(r["diff"], r.diff_lo, r.diff_hi, 2),
                        interval(*b.loc[(src, mode, i)]),
                    ]
                )
    return lines(rows)


def matched():
    z = pd.read_csv(T / "matched_models.csv").query("epoch==16").set_index(["data", "code"])
    rows = []
    for src, label in [*DATA.items(), ("noaa", "Temperature")]:
        for code, name in [
            ("bolt", "Chronos-Bolt Tiny"),
            ("patch", "PatchTST variant"),
            ("linear", "Linear"),
            ("scale70", "Single readings, 70\\%"),
            ("scale30", "Single readings, 30\\%"),
        ]:
            if (src, code) not in z.index:
                continue
            r = z.loc[(src, code)]
            rows.append(
                [
                    label if code == "bolt" else "",
                    name,
                    fmt(r.train),
                    fmt(r.held),
                    interval(r.gap, r.lo, r.hi),
                    interval(r.later, r.later_lo, r.later_hi) if src != "noaa" else "--",
                ]
            )
    return lines(rows)


def schedules():
    z = pd.read_csv(T / "origins.csv").set_index(["data", "arm"])
    rows = []
    for src, label in DATA.items():
        for arm, name in [
            ("incumbent", "16:30, target day"),
            ("all_leads", "16:30, all leads"),
            ("native", "Sampled origins"),
        ]:
            r = z.loc[(src, arm)]
            rows.append(
                [
                    label if arm == "incumbent" else "",
                    name,
                    fmt(r.train_gain),
                    fmt(r.held_gain),
                    interval(r.gap, r.lo, r.hi),
                    fmt(r.later_a, 2),
                    fmt(r.later_b, 2),
                    interval(r.later_gain, r.later_lo, r.later_hi),
                ]
            )
    return lines(rows)


def new_times():
    z = pd.read_csv(T / "intermediate.csv")
    rows = []
    for src, label in DATA.items():
        for i, origin in [(1, "17:00"), (2, "20:00"), (12, "Both")]:
            r = z[(z.data == src) & (z["mode"] == "issue_lead") & (z.assigned == i)].iloc[0]
            rows.append(
                [
                    label if i == 1 else "",
                    origin,
                    interval(r.train_pct, r.train_pct_lo, r.train_pct_hi),
                    interval(r.held_pct, r.held_pct_lo, r.held_pct_hi),
                    interval(r.gap, r.gap_lo, r.gap_hi),
                ]
            )
    return lines(rows)


def plot():
    df = pd.read_csv(T / "origins.csv").set_index(["data", "arm"])
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.24))
    for j, (src, label) in enumerate(DATA.items()):
        ax = fig.add_axes([0.199 + 0.414 * j, 0.225, 0.373, 0.621])
        ax.set_xlim(-9, 13)
        ax.set_ylim(-0.5, 6.65)
        ax.set_xticks([-8, -4, 0, 4, 8, 12])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=fs.INK, lw=0.8, zorder=1)
        ax.axhline(3, color=fs.LIGHT, linewidth=0.55)
        ax.text(0, 1.12, "ab"[j], fontweight="bold", transform=ax.transAxes, fontsize=8)
        ax.text(
            0.06,
            1.12,
            ["SENSE, 77 clinical sites", "Portugal, 80 customers"][j],
            transform=ax.transAxes,
            fontsize=8,
        )
        for k, arm in enumerate(["incumbent", "native"]):
            d = df.loc[(src, arm)]
            for l, (v, title, marker, col) in enumerate(
                [
                    ("train", "Training records", "s", fs.INK),
                    ("held", "Same records held out", "o", fs.BOLT_TIME),
                    ("later", "Later dates", "D", fs.BOLT_HISTORY),
                ]
            ):
                x, lo, hi = [d[v + "_" + metric] for metric in ("gain", "lo", "hi")]
                y = (6 - 4 * k) - l
                ax.plot([lo, hi], [y, y], color=col, lw=1.2, solid_capstyle="round")
                ax.plot([x], [y], marker=marker, color=col, ms=4.2, mec="white", mew=0.35)
                if j == 0:
                    ax.text(
                        -9.8,
                        y,
                        title,
                        ha="right",
                        va="center",
                        fontsize=7.5,
                        color=fs.INK,
                        clip_on=False,
                    )
            ax.text(
                -8.8,
                6.5 - 4 * k,
                ["16:30 only", "Sampled origins"][k],
                ha="left",
                va="center",
                fontsize=7.5,
                weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
            )
        ax.tick_params(axis="x", pad=2, length=2)
    fig.text(
        0.587, 0.014, "Reduction in CRPS after the midnight update (%)", fontsize=8, ha="center"
    )
    folder = Path(os.environ.get("AUDIT_FIGURES", ROOT / "figures"))
    folder.mkdir(exist_ok=True, parents=True)
    fs.save(fig, folder, "update")


if __name__ == "__main__":
    plot()
