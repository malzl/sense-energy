"""Final comparison plots from aggregate results, with no case-level files.

Figure 4: the nested mixture minus each comparator, with paired 95% intervals (capped bars). The
second comparator changes across panels (duration model, containment model, direct prediction,
each mixed equally with history); the caption names them and states which sign favours the nested
forecast. Figure 6: median time per batch with interquartile shading.
"""

import matplotlib.pyplot as plt
import pandas as pd
from figures import WIDTH, blue, gray, grid, letter, orange, save, signed, src, teal
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

domains = ["nhs", "electricity", "redset"]
names = ["Clinical sites", "Electricity clients", "Database instances"]


def table(d):
    return pd.read_csv(src / (d + "_" + d + "_100_413-103-1709.csv"))


PANELS = [  # metric, specialist, x label
    ("duration", "length_mix", "Duration CRPS difference (h)"),
    ("gap", "survival_mix", "Gap CRPS difference (pp)"),
    ("nine", "value_mix", "Capacity used difference (pp)"),
]
COMPARATORS = [("Historical forecast", blue, "o", 0.14), ("Specialist forecast", orange, "s", -0.14)]


def contrasts():
    f = plt.figure(figsize=(WIDTH, 2.0))
    rows = []
    left0, width, gap = 0.165, 0.248, 0.034
    for j, (metric, ref, xlabel) in enumerate(PANELS):
        left = left0 + (width + gap) * j
        ax = f.add_axes([left, 0.3, width, 0.62])
        letter(f, 0.003 if j == 0 else left - 0.028, 0.99, "abc"[j])
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks(range(3), names[::-1] if j == 0 else ["", "", ""])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        for y in range(3):
            ax.axhline(y, color=grid, lw=0.5, zorder=0)
        ax.axvline(0, color=gray, lw=0.8, zorder=1)
        ends = []
        for i, d in enumerate(domains):
            t = table(d)
            for (_label, c, m, shift), r in zip(COMPARATORS, ("history", ref), strict=True):
                z = t.query('metric==@metric and ref==@r and method=="nested_mix"').iloc[0]
                a = z["diff"]
                assert z.low <= a <= z.high
                rows.append(
                    dict(domain=d, metric=metric, reference=r, contrast=a, low=z.low, high=z.high)
                )
                ends += [z.low, z.high]
                ax.errorbar(a, 2 - i + shift, xerr=[[a - z.low], [z.high - a]], color=c,
                            marker=m, markersize=3.8, elinewidth=1.0, capsize=1.8,
                            capthick=0.8, zorder=3)
        lo, hi = min(ends + [0]), max(ends + [0])
        pad = 0.07 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)  # every interval end stays inside the axes
        ax.xaxis.set_major_formatter(signed)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    handles = [Line2D([], [], color=c, marker=m, ms=3.8, lw=1.0) for _, c, m, _ in COMPARATORS]
    f.legend(handles, [label for label, *_ in COMPARATORS], loc="center", ncol=2,
             bbox_to_anchor=(left0 + 1.5 * width + gap, 0.045), handlelength=1.8)
    pd.DataFrame(rows).to_csv(src / "contrasts.csv", index=False)
    save(f, "comparisons")


def cost():
    data = pd.read_csv(src / "complexity.csv")
    at = data[data["T"] == 192].set_index("method").median_ms
    assert round(at["dense"]) == 162 and round(at["sums"], 1) == 5.0
    assert data[data.method == "dense"]["T"].max() == 192
    f = plt.figure(figsize=(0.84 * WIDTH, 2.03))
    ax = f.add_axes([0.12, 0.25, 0.845, 0.72])
    for name, color, marker, ls, lab in [
        ("dense", orange, "s", "--", "Dense product"),
        ("sums", teal, "o", "-", "Two cumulative sums"),
    ]:
        v = data[data.method == name]
        ax.plot(v["T"], v.median_ms, color=color, ls=ls, label=lab, marker=marker, ms=3.8)
        ax.fill_between(v["T"], v.q25, v.q75, color=color, alpha=0.18, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([24, 48, 96, 192, 384, 768], ["24", "48", "96", "192", "384", "768"])
    ax.minorticks_off()
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_ylabel("Time per batch (ms)")
    ax.set_xlabel("Forecast horizon (steps)")
    ax.grid(which="major", axis="y", lw=0.5, color=grid)
    ax.legend(loc="lower right", handlelength=2.6)
    save(f, "runtime")


if __name__ == "__main__":
    contrasts()
    cost()
