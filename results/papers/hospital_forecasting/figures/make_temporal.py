"""Issue-time example and prospective tests of the value of recent site measurements."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import INK, configure, panel

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
LEADS = [1, 2, 3, 7, 14]
BLUE, RUST, GREY = "#39729A", "#A56442", "#686868"


def example():
    import sys

    sys.path.insert(0, str(PAPER.parents[2] / "code/scripts/hospital_forecast"))
    from design import DATES, load, positions
    from engineered_scores import SitePanel
    from horizon_design import TZ, at_lead, path_for

    out, keys, arrays = load("main")
    test = keys[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    date = test.loc[
        test.scheduled & ~test.holiday.astype(bool) & test.day.dt.weekday.lt(5), "day"
    ].min()
    index = np.flatnonzero(
        (test.day.eq(date) & test.n.eq(48)).to_numpy() & (panel.mask.sum(axis=1) == 48)
    )
    t = positions(test)[0][index, :48]
    cutoff = at_lead(test.iloc[index], arrays, 1)["last"].to_numpy()
    np.testing.assert_array_equal(cutoff, cutoff[0])
    clock = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    midnight = date.tz_localize(TZ)
    utc_ns = arrays["utc"]
    day_ns = 86_400_000_000_000
    past = np.flatnonzero((utc_ns >= midnight.value - 15 * day_ns) & (utc_ns <= utc_ns[cutoff[0]]))
    j = test.j.to_numpy()[index]
    complete = np.isfinite(arrays["y"][np.ix_(past, j)]).all(axis=0)
    index, j, t = index[complete], j[complete], t[complete]
    localday = clock.tz_localize(None).normalize()
    trained = (localday >= DATES["main"][0]) & (localday <= DATES["main"][1])
    scale = np.nanmean(arrays["y"][trained], axis=0, dtype=np.float64)[j]
    observed = 100 * (arrays["y"][t, j[:, None]] / scale[:, None]).mean(axis=0)
    history = 100 * (arrays["y"][np.ix_(past, j)] / scale).mean(axis=1)
    target = {"Observed": observed}
    for h in (1, 14):
        grid = np.load(path_for(out, "chronos2_load", h), mmap_mode="r")
        target[f"D{h} median"] = 100 * (grid[index, :48, 6] / scale[:, None]).mean(axis=0)
        if h == 1:
            for k, kind in [(1, "D1 lower"), (11, "D1 upper")]:
                target[kind] = 100 * (grid[index, :48, k] / scale[:, None]).mean(axis=0)
    return date, len(j), (utc_ns[past] - midnight.value) / day_ns, history, target


def assemble():
    date, n, x, y, target = example()
    data = []

    def record(panel, series, xs, ys, unit, **extra):
        for v, w in zip(xs, ys, strict=True):
            data.append(dict(panel=panel, series=series, x=v, value=w, unit=unit, **extra))

    label = "% of site training mean import"
    support = {"sites": n, "target_date": str(date.date())}
    record("a history", "Observed", x, y, label, **support)
    hours = np.arange(48) / 2
    for series in ("D1 lower", "D1 upper", "Observed", "D1 median", "D14 median"):
        record("a target", series, hours, target[series], label, **support)
    summary = pd.read_csv(PAPER / "revision/temporal_summary.csv").query("study=='main'")
    for group in ("high", "middle", "low"):
        rows = summary[summary.group.eq(group) & summary.model.str.startswith("Chronos")].copy()
        rows["lead"] = rows.model.str.extract(r"D(\d+)").astype(int)
        rows = rows.sort_values("lead")
        record(
            "b",
            group.title(),
            rows.lead,
            rows.ncrps,
            "site-normalised CRPS (%)",
            sites=rows.sites.iloc[0],
            dates=rows.dates.iloc[0],
        )
    for i, (arm, name) in enumerate(
        [
            ("other-site D1", "Other sites, D1"),
            ("own D14", "Own site, D14"),
            ("own D1", "Own site, D1"),
        ]
    ):
        row = summary[summary.group.eq("all") & summary.model.eq(arm)].iloc[0]
        record(
            "c",
            name,
            [i],
            [row.change],
            "change in site-normalised CRPS (pp)",
            lo=row.lo,
            hi=row.hi,
            sites=row.sites,
            dates=row.dates,
        )
    return pd.DataFrame(data)


def draw(data):
    configure()
    fig = plt.figure(figsize=(180 / 25.4, 107 / 25.4))
    panel(fig, 0.012, 0.964, "a", "Meter history and target day")
    hist = data[data.panel.eq("a history")]
    target = data[data.panel.eq("a target")].pivot(index="x", columns="series", values="value")
    # Both profiles use site-wise scaling and the same vertical limits.
    ax = fig.add_axes([0.101, 0.627, 0.423, 0.245])
    ax.plot(hist.x, hist.value, color=INK, lw=0.8)
    for h in LEADS[::-1]:
        t = -h + 16.5 / 24
        ax.axvline(t, color="#979797", lw=0.65, ls=(0, (2, 2)))
        ax.text(t, 1.015, f"D{h}", ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set(
        xlim=(-15, 0),
        ylim=(48, 162),
        yticks=[50, 75, 100, 125, 150],
        xticks=[-14, -10, -7, -3, 0],
        ylabel="Import (% of site mean)",
        xlabel="Days from target midnight",
    )
    ax = fig.add_axes([0.592, 0.627, 0.379, 0.245], sharey=ax)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.spines["left"].set_visible(False)
    ax.fill_between(
        target.index, target["D1 lower"], target["D1 upper"], color=BLUE, alpha=0.19, lw=0
    )
    for series, name, color, ls in [
        ("Observed", "Observed", INK, "-"),
        ("D1 median", "D1", BLUE, "-"),
        ("D14 median", "D14", RUST, (0, (4, 2))),
    ]:
        ax.plot(target.index, target[series], label=name, color=color, ls=ls, lw=1.15)
    ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24], xlabel="Target hour (local time)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.0),
        ncol=3,
        borderaxespad=0,
        handlelength=1.35,
        handletextpad=0.4,
        columnspacing=0.9,
    )

    panel(fig, 0.012, 0.429, "b", "Weekly variability")
    panel(fig, 0.532, 0.429, "c", "Weekly profile updates")
    ax = fig.add_axes([0.101, 0.124, 0.298, 0.247])
    for key, color, marker in [("High", RUST, "s"), ("Middle", GREY, "^"), ("Low", BLUE, "o")]:
        d = data[(data.panel == "b") & (data.series == key)].sort_values("x")
        ax.plot(d.x, d.value, lw=1.15, ms=3, marker=marker, color=color)
        ax.annotate(
            key,
            (d.x.iloc[-1], d.value.iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=color,
            annotation_clip=False,
        )
    ax.set(
        xlim=(0.5, 14.5),
        ylim=(4, 23),
        yticks=[5, 10, 15, 20],
        xticks=LEADS,
        xlabel="Forecast lead (days)",
        ylabel="Site nCRPS (%)",
    )

    ax = fig.add_axes([0.696, 0.124, 0.271, 0.247])
    d = data[data.panel.eq("c")].sort_values("x")
    ax.axvline(0, color="#858585", lw=0.7, ls=(0, (3, 2)))
    ax.errorbar(
        d.value,
        d.x,
        xerr=[d.value - d.lo, d.hi - d.value],
        color=BLUE,
        fmt="o",
        ms=4,
        capsize=2,
        lw=1.15,
    )
    ax.set(
        yticks=d.x,
        yticklabels=d.series,
        ylim=(2.65, -0.65),
        xlim=(-6.1, 0.2),
        xticks=[-6, -4, -2, 0],
        xlabel="Change in site nCRPS (pp)",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.savefig(
        HERE / "temporal_information.pdf",
        metadata={"Title": "Timing and source of meter information", "CreationDate": None},
    )
    plt.close(fig)


def main(from_csv=False):
    source = PAPER / "revision/temporal_figure_data.csv"
    if from_csv:
        data = pd.read_csv(source)
    else:
        data = assemble()
        data.to_csv(source, index=False)
    draw(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-csv", action="store_true", help="Render the supplied aggregate figure table."
    )
    main(parser.parse_args().from_csv)
