"""Reproduce the calendar-error figure from the native Chronos-2 day-ahead replay."""

import numpy as np
import pandas as pd
from figure_style import configure, panel
from make_methods import (
    DENSE,
    EVENT,
    GREEN,
    HERE,
    INK,
    LIGHT,
    MAIN,
    MUTED,
    Line2D,
    axes,
    plt,
)

BANK = "bank holiday"
AFTER = "day after a bank holiday"
ORDINARY = "ordinary day"
SITE_QUERY = (
    "study == 'main' and lead == 1 and model == 'chronos2_load' and dimension == 'calendar_kind'"
)


def clock(fig, hourly):
    panel(fig, 0.018, 0.962, "a", "Hourly bias")
    ax = axes(fig, [0.087, 0.595, 0.37, 0.316])
    ax.axhline(0, color=LIGHT, lw=0.8, zorder=1)
    for group, label, color, style in [
        (BANK, "Bank holiday", EVENT, "-"),
        (AFTER, "Working day after", GREEN, (0, (5, 2))),
        (ORDINARY, "Ordinary day", MUTED, (0, (1.3, 1.3))),
    ]:
        group_data = hourly[hourly.group.eq(group)].sort_values("local_hour")
        ax.plot(group_data.local_hour, group_data.site_bias, c=color, lw=1.6, ls=style, label=label)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23], ["00", "04", "08", "12", "16", "20", "23"])
    ax.set_yticks([-20, 0, 20, 40, 60])
    ax.set_ylim(-33, 70)
    ax.set_xlabel("Local hour", labelpad=2)
    ax.set_ylabel("Mean site bias (%)", labelpad=2)
    for group, text, colour, hour, xytext in [
        (BANK, "Bank holiday", EVENT, 12, (11.4, 61.5)),
        (ORDINARY, "Ordinary day", MUTED, 4, (3.3, 10.5)),
        (AFTER, "Next working day", GREEN, 9, (5.0, -25.7)),
    ]:
        bias = hourly.loc[hourly.group.eq(group) & hourly.local_hour.eq(hour), "site_bias"].item()
        ax.annotate(
            text,
            (hour, bias),
            xytext,
            ha="center",
            va="center",
            color=colour,
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": colour},
        )


def swarm_positions(ax, bias, row):
    """Pack markers in display space while keeping each site's exact bias coordinate."""
    bias = np.asarray(bias)
    x = ax.transData.transform(np.column_stack((bias, np.full(len(bias), row))))[:, 0]
    diameter = 2.85 * ax.figure.dpi / 72
    offsets = np.zeros(len(x))
    for i in range(len(x)):
        nearby = np.where(np.abs(x[:i] - x[i]) < diameter)[0]
        if not len(nearby):
            continue
        clearance = np.sqrt(np.maximum(0, diameter**2 - (x[i] - x[nearby]) ** 2))
        options = np.r_[0, offsets[nearby] + clearance, offsets[nearby] - clearance]
        for offset in sorted(options, key=abs):
            if np.all(np.abs(offset - offsets[nearby]) >= clearance - 1e-8):
                offsets[i] = offset
                break
    px_per_y = ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1]
    return row + offsets / px_per_y


def site_distribution(fig, sites):
    panel(fig, 0.520, 0.962, "b", "Site bias")
    ax = axes(fig, [0.553, 0.595, 0.416, 0.316])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_xscale("asinh", linear_width=20)
    ax.set_xlim(-68, 267)
    ax.set_ylim(-0.45, 1.89)
    ax.set_xticks([-60, -20, 0, 20, 60, 120, 250], ["−60", "−20", "0", "20", "60", "120", "250"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks([])
    ax.axvline(0, color=LIGHT, lw=0.75, zorder=0)
    ax.set_xlabel("Site bias (%)", labelpad=2)
    for group, label, row, colour in [
        (BANK, "Bank holiday", 1.24, EVENT),
        (AFTER, "Next working day", 0.12, GREEN),
    ]:
        data = sites[sites.group.eq(group)].sort_values("site_bias")
        # Sorting by the outcome also makes the packing reproducible across file row orders.
        ys = swarm_positions(ax, data.site_bias, row)
        for inpatient in [True, False]:
            mask = data.inpatient.eq(inpatient).to_numpy()
            ax.scatter(
                data.site_bias[mask],
                ys[mask],
                s=5.8,
                linewidths=0.5,
                edgecolors=colour,
                facecolors=colour if inpatient else "white",
                zorder=3,
            )
        median = data.site_bias.median()
        ax.text(-65, row + 0.47, label, va="baseline", color=colour)
        ax.plot([median, median], [row - 0.30, row - 0.19], c=INK, lw=0.95)
        ax.text(
            median,
            row - 0.315,
            f"{median:+.1f}".replace("-", "−") + "%",
            ha="center",
            va="top",
            color=INK,
        )
    markers = [
        Line2D(
            [],
            [],
            lw=0,
            marker="o",
            ms=3.0,
            markerfacecolor=c,
            markeredgecolor=MUTED,
            markeredgewidth=0.7,
            label=s,
        )
        for c, s in [(MUTED, "Inpatient"), ("white", "Other clinical")]
    ]
    fig.legend(
        handles=markers,
        loc="center right",
        bbox_to_anchor=(0.974, 0.495),
        ncol=2,
        frameon=False,
        handlelength=0.8,
        columnspacing=1.5,
    )


def paired_coverage(fig, pairs):
    panel(fig, 0.018, 0.428, "c", "Trust peak coverage")
    ax = axes(fig, [0.087, 0.146, 0.72, 0.220])
    ax.set_ylim(-4, 105)
    ax.set_xlim(-0.45, len(pairs) + 0.72)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Peaks covered (%)", labelpad=2)
    ax.axvspan(len(pairs) - 0.54, len(pairs) + 0.72, color="#F1F4F4", zorder=0)
    ax.axhline(80, c=MUTED, ls=(0, (2.5, 2.5)), lw=0.8)
    holiday = pairs.peak_coverage80_pct_event.to_numpy()
    normal = pairs.peak_coverage80_pct_normal.to_numpy()
    positions = np.arange(len(pairs) + 1)
    for i, (h, n) in enumerate(
        zip(np.r_[holiday, holiday.mean()], np.r_[normal, normal.mean()], strict=True)
    ):
        # A small offset reveals equal-valued paired observations.
        ax.plot([i - 0.09, i + 0.09], [h, n], color=LIGHT if i < len(pairs) else MUTED, lw=1.05)
        ax.scatter(i - 0.09, h, marker="D", s=17, facecolor=EVENT, edgecolor=EVENT, zorder=4)
        ax.scatter(
            i + 0.09, n, marker="o", s=19, facecolor="white", edgecolor=INK, lw=0.9, zorder=4
        )
    for name, value, colour in [
        ("Matched day", normal.mean(), INK),
        ("Bank holiday", holiday.mean(), EVENT),
    ]:
        ax.text(
            1.015,
            value,
            f"{name}\n{value:.1f}%",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            color=colour,
            clip_on=False,
        )
    ax.text(-0.17, 81.5, "Nominal 80%", color=MUTED, va="bottom")
    labels = [
        f"{date.day} {date:%b}"
        + (f"\n{date:%Y}" if i == 0 or date.year != pairs.day.iloc[i - 1].year else "")
        for i, date in enumerate(pairs.day)
    ]
    ax.set_xticks(positions, [*labels, "Mean"])
    ax.set_xlabel("Bank holiday date", labelpad=2)


def main():
    configure()
    hourly = pd.read_csv(DENSE / "dense_hourly.csv").query(SITE_QUERY)
    sites = pd.read_csv(DENSE / "dense_sites.csv").query(SITE_QUERY)
    sites = sites.merge(
        pd.read_csv(MAIN / "roster.csv", usecols=["site", "inpatient"]),
        on="site",
        validate="many_to_one",
    )
    pairs = pd.read_csv(DENSE / "dense_trust_paired_dates.csv", parse_dates=["day", "control"])
    pairs = pairs.query(
        "study == 'main' and family == 'calendar' and arm == 'load' and group == @BANK"
    ).sort_values("day")
    if (
        sites[sites.group.isin([BANK, AFTER])].duplicated(["group", "site"]).any()
        or pairs.day.duplicated().any()
    ):
        raise ValueError("Site and date summaries must have one row per plotted observation")
    fig = plt.figure(figsize=(180 / 25.4, 122 / 25.4), facecolor="white")
    clock(fig, hourly)
    site_distribution(fig, sites)
    paired_coverage(fig, pairs)
    fig.savefig(
        HERE / "calendar_errors.pdf",
        metadata={
            "Title": "Day-ahead errors on bank holidays and matched dates",
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
