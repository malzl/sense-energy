"""Reproduce the forecast-design figure from the two main-cohort archives."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import configure, panel
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[3] / "results/experiments/hospital_forecast/main"
DENSE = MAIN / "special_days"
INK = "#20272C"
MUTED = "#536168"
LIGHT = "#C4CDCF"
BLUE = "#0072B2"
ORANGE = "#B34C00"
GREEN = "#00765E"
EVENT = "#925B78"
PERIODS = 6 * 48


def example():
    calendar = pd.read_csv(DENSE / "calendar.csv", parse_dates=["day"]).set_index("day")
    day = calendar.index[calendar.bank_holiday].min()
    pairs = pd.read_csv(
        DENSE / "matched_calendar_complete_d1_allocation.csv", parse_dates=["day", "control"]
    )
    pair = pairs[
        pairs.family.eq("calendar")
        & pairs.group.eq("bank holiday")
        & pairs.day.eq(day)
        & pairs.status.eq("scored")
    ].iloc[0]
    rows = pd.read_parquet(DENSE / "daily_issues.parquet")
    on_day = rows[rows.day.eq(day)]
    if not on_day.n.eq(48).all():
        raise ValueError("This illustrated example requires a 48-slot target day")
    with np.load(MAIN / "panel.npz") as panel:
        raw = panel["y"]
        utc = pd.to_datetime(panel["utc"], unit="ns", utc=True).tz_convert("Europe/London")
    site = on_day.j.to_numpy()[:, None]
    last = on_day["last"].to_numpy()[:, None]
    target = on_day["first"].to_numpy()[:, None]
    past = raw[last + np.arange(-671, 1), site]
    history = past[:, -PERIODS:]
    observed = raw[target + np.arange(48), site]
    scale = np.nanmean(past, axis=1)
    keep = (
        np.isfinite(history).all(axis=1)
        & np.isfinite(observed).all(axis=1)
        & np.isfinite(scale)
        & (scale > 0)
    )
    scale = scale[keep]
    midnight = day.tz_localize("Europe/London")
    ix = on_day.index[keep]
    chronos = np.load(DENSE / "daily_common.npy", mmap_mode="r")[ix, :48, :]
    tree = np.load(DENSE / "daily_lgb_calendar.npy", mmap_mode="r")[ix, :48, :]
    # The common levels include 0.1, 0.5 and 0.9 at indices 1, 6 and 11.
    preds = (chronos, tree, (chronos + tree) * 0.5)
    show = [100 * (q[..., [1, 6, 11]] / scale[:, None, None]).mean(axis=0) for q in preds]
    history_time = (utc[last[0, 0] + np.arange(1 - PERIODS, 1)] - midnight) / pd.Timedelta(days=1)
    issue = (on_day.issue.iloc[0] - midnight) / pd.Timedelta(days=1)
    actual = 100 * (observed[keep] / scale[:, None]).mean(axis=0)
    hist = 100 * (history[keep] / scale[:, None]).mean(axis=0)
    assert calendar.loc[pair.control, "clean_normal"] and pair.control.dayofweek == day.dayofweek
    return day, pair.control, calendar, history_time.to_numpy(), hist, issue, actual, show, len(ix)


def axes(fig, box):
    return fig.add_axes(box)


def origin_panel(fig, day, history_time, history, issue, target):
    panel(fig, 0.018, 0.967, "a", "August 2025")
    ax = axes(fig, [0.092, 0.714, 0.881, 0.182])
    ax.axvspan(0, 1, color="#E9F1F4", zorder=0)
    ax.axvline(issue, color=MUTED, ls=(0, (3, 2)), lw=0.8)
    ax.plot(history_time, history, color=INK, lw=0.95)
    ax.plot(np.arange(48) / 48, target, color=INK, lw=1.1)
    ax.set_xlim(history_time.min(), 1)
    ymin, ymax = (
        0.94 * min(np.min(history), np.min(target)),
        1.08 * max(np.max(history), np.max(target)),
    )
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Site import (%)", labelpad=3)
    ticks = np.arange(-6, 1)
    labels = [(day + pd.Timedelta(days=int(t))).strftime("%a %d") for t in ticks]
    ax.set_xticks(ticks, labels)
    ax.annotate(
        "Issue 16:30",
        (issue, 1),
        xycoords=("data", "axes fraction"),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        color=MUTED,
    )
    ax.annotate(
        "Target day",
        (0.50, 1),
        xycoords=("data", "axes fraction"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        color=BLUE,
    )


def models_panel(fig, actual, predictions):
    panel(fig, 0.018, 0.623, "b", "Bank holiday forecasts")
    series = [("Chronos-2", BLUE), ("Calendar LightGBM", ORANGE), ("Combination", GREEN)]
    hours = np.arange(48) / 2
    for i, ((name, colour), quantiles) in enumerate(zip(series, predictions, strict=True)):
        start = 0.092 + i * 0.312
        ax = axes(fig, [start, 0.388, 0.257, 0.168])
        ax.set_title(name, loc="left", pad=4)
        ax.fill_between(hours, quantiles[:, 0], quantiles[:, 2], color=colour, alpha=0.22, lw=0)
        ax.plot(hours, quantiles[:, 1], color=colour, lw=1.05, ls="--")
        ax.plot(hours, actual, color=INK, lw=0.93)
        ax.set_xlim(0, 23.5)
        ax.set_ylim(45, 180)
        ax.set_xticks([0, 6, 12, 18], ["00", "06", "12", "18"])
        ax.set_yticks([60, 100, 140, 180])
        if i == 0:
            ax.set_ylabel("Site import (%)", labelpad=3)
        else:
            ax.tick_params(labelleft=False)
    fig.legend(
        handles=[
            Line2D([], [], lw=1.2, color=INK, label="Observed"),
            Line2D([], [], lw=1.1, ls="--", color=MUTED, label="Forecast median"),
            Patch(facecolor="#C7D4DA", lw=0, label="80% interval"),
        ],
        loc="center right",
        bbox_to_anchor=(0.984, 0.627),
        frameon=False,
        ncol=3,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.55,
    )
    fig.text(
        0.526,
        0.315,
        "Local hour",
        ha="center",
        va="center",
        color=MUTED,
    )


def evaluation_panel(fig, day, control, full_calendar):
    panel(fig, 0.018, 0.245, "c", "Evaluation dates")
    week0 = min(day, control) - pd.Timedelta(days=7)
    week1 = max(day, control) + pd.Timedelta(days=2)
    calendar = full_calendar.loc[week0:week1].copy()
    offsets = (calendar.index - day).days.to_numpy()
    left, right = offsets.min() - 0.7, offsets.max() + 0.7
    ax = fig.add_axes([0.287, 0.055, 0.666, 0.145])
    ax.set(xlim=(left, right), ylim=(-0.46, 2.45))
    ax.set_axis_off()
    rows = ["Scheduled benchmark", "Day-ahead replay", "Matched weekdays"]
    for row, name in enumerate(rows):
        ax.text(left - 0.5, 2 - row, name, ha="right", va="center", clip_on=False)
    for pos in offsets:
        ax.plot(pos, 2, ".", color=LIGHT, ms=2.3)
    selected = calendar.original_scheduled.to_numpy()
    ax.scatter(offsets[selected], np.full(selected.sum(), 2), s=19, color=BLUE, zorder=3)
    ax.scatter(offsets, np.ones(len(offsets)), s=16, facecolor=BLUE, linewidth=0)
    delta = (control - day).days
    ax.plot([0, delta], [0, 0], c=MUTED, lw=0.7)
    ax.scatter([0], [0], marker="D", s=24, color=EVENT, zorder=3)
    ax.scatter([delta], [0], marker="o", s=23, facecolor="white", edgecolor=INK, lw=1.0, zorder=3)
    for pos, val, suffix, colour in [
        (0, day, "bank holiday", EVENT),
        (delta, control, "ordinary", INK),
    ]:
        label = f"{val.day} {val:%b}, {suffix}"
        ax.text(pos, -0.42, label, va="top", ha="center", color=colour, clip_on=False)


def main():
    configure()
    day, control, calendar, time, past, issue, target, predictions, sites = example()
    fig = plt.figure(figsize=(180 / 25.4, 129 / 25.4), facecolor="white")
    origin_panel(fig, day, time, past, issue, target)
    models_panel(fig, target, predictions)
    evaluation_panel(fig, day, control, calendar)
    fig.savefig(
        HERE / "methods.pdf",
        metadata={"Title": "Forecast issue, model comparison and evaluation dates"},
    )
    plt.close(fig)
    print(f"Illustrated {day.date()} with {sites} sites and control {control.date()}.")


if __name__ == "__main__":
    main()
