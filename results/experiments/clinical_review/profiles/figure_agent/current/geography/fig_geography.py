"""Geography figure (paper agent's ``geography_brief.md``, 22 December 2026). No forecasts.

a  sites by latitude third, with the mix of services                              81 x 60 mm
b  monthly temperature and weekday demand by third                                81 x 60 mm
c  daily curves: median and middle half of sites, by third, weekdays and weekends 168 x 58 mm
d  northern minus southern third at four stages: power and morning peaks           81 x 50 mm
e  correlation between sites by distance: daily temperature above, demand below    81 x 50 mm

Input: aggregate tables in ``profiles/geography`` (hospital_profiles/paper_geography.py). The map
uses the symbols and separation of ``fig1/fig1a_data.py``; positions stay in memory.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent / "fig5_weather"), str(HERE.parent / "fig1")]

import fig1a_data as M  # noqa: E402
import fig5_weather as F  # noqa: E402
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

N = F.N
TABLES = HERE.parents[2] / "geography"
BANDS = {  # colour, line style, marker face (shapes stay with the service groups)
    "northern": ("#01665E", "-", "#01665E"),
    "middle": ("#A3A3A3", "-", "#A3A3A3"),
    "southern": ("#8C510A", (0, (3.2, 1.4)), "#FFFFFF"),
}
GROUPS = {
    "acute": "acute",
    "other_inpatient": "other inpatient",
    "other_clinical": "other clinical",
}
LABEL = N.FONT["label"]


def bands(s):
    """Latitude third of every site, from unrounded latitude, aligned with fig1a_data.sites()."""
    from estate import roster  # on the path after M.sites()

    s = s.assign(site_code=roster().sort_values("j").index)
    geo = pd.read_parquet(M.ROOT / "code/data/geo/sites_geo.parquet").drop_duplicates("site_code")
    lat = geo.set_index("site_code").latitude
    s["band"] = pd.qcut(
        lat.loc[s.site_code].to_numpy(), 3, labels=["southern", "middle", "northern"]
    ).astype(str)
    return s


def where():
    s = bands(M.sites())
    cover = pd.read_csv(TABLES / "coverage.csv").set_index("band")
    assert s.band.value_counts().to_dict() == cover.sites.to_dict()
    land = gpd.read_file(M.ROOT / "code/data/geo/nhs_regions_en.geojson").to_crs(27700)
    land.geometry = land.geometry.simplify(850)
    fig = F.figure(81.0, 60.0)
    h = 59.0
    scale = (M.YLIM[1] - M.YLIM[0]) / h
    width = (M.XLIM[1] - M.XLIM[0]) / scale
    ax = F.axes_mm(fig, 0, 0.5, width, h)
    ax.axis("off")
    land.dissolve().plot(
        ax=ax, facecolor=N.MAP["land"], edgecolor=N.MAP["coast"], linewidth=N.LW["reference"] * 0.5
    )
    ax.set(xlim=M.XLIM, ylim=M.YLIM)
    s = s.sort_values(["band", "e", "n"], kind="stable").reset_index(drop=True)
    anchor = np.c_[(s.e - M.XLIM[0]) / scale, (s.n - M.YLIM[0]) / scale]
    xy = M.separate(
        anchor + np.random.default_rng(7).normal(0, 0.05, anchor.shape), anchor, M.MIN_GAP
    )
    for b, (colour, _, _) in BANDS.items():
        for g, key in GROUPS.items():
            m = (s.band.eq(b) & s.group.eq(g)).to_numpy()
            shape = N.GROUP3_MARKER[key]
            ax.plot(M.XLIM[0] + xy[m, 0] * scale, M.YLIM[0] + xy[m, 1] * scale, ls="none", marker=shape, ms=M.F.marker_size(shape) * 0.72,
                    color=colour, mec="white", mew=0.25)  # fmt: skip
    # Mix of services: one bar per third, ordered north to south.
    bar = F.axes_mm(fig, width + 6.0, 19.0, 81 - width - 7.5, 32.0)
    N.style_axis(bar)
    for i, b in enumerate(BANDS):
        x = 0
        for g, key in GROUPS.items():
            v = cover.loc[b, g]
            bar.barh(i, v, left=x, height=0.55, color=N.GROUP3[key], ec="white", lw=0.4)
            x += v
        bar.plot(0.6, i - 0.52, "o", ms=4.0, color=BANDS[b][0], clip_on=False)
        bar.text(2.2, i - 0.52, f"{b} third", va="center", fontsize=LABEL)
    bar.set(ylim=(2.45, -0.85), xlim=(0, 27), yticks=[], xticks=[0, 10, 20])
    bar.spines["left"].set_visible(False)
    bar.set_xlabel("Number of sites", labelpad=1.5)
    fig.legend([Line2D([], [], ls="none", marker=N.GROUP3_MARKER[k], ms=M.F.marker_size(N.GROUP3_MARKER[k]), color=N.GROUP3[k]) for k in GROUPS.values()], list(GROUPS.values()), loc="lower left", bbox_to_anchor=((width + 5.0) / 81, 0.0),
               ncol=1, frameon=False, borderpad=0, fontsize=F.TICK, handlelength=1.1, labelspacing=0.3)  # fmt: skip
    N.save(fig, "geography_sites", data=cover.reset_index())


def seasons():
    d = pd.read_csv(TABLES / "monthly.csv")
    fig = F.figure(81.0, 60.0)
    rows = (
        ("temperature_c", "Realised\ntemperature (°C)", 34.5, (2, 20), [5, 10, 15, 20]),
        ("weekday_pct", "Demand (%)", 11.5, (75, 148), [80, 100, 120, 140]),
    )
    for metric, label, bottom, ylim, ticks in rows:
        ax = F.axes_mm(fig, 15.0, bottom, 64.5, 20.0)
        N.style_axis(ax)
        for k, (b, (colour, ls, face)) in enumerate(BANDS.items()):
            g = d[d.metric.eq(metric) & d.band.eq(b)].sort_values("month")
            x = g.month + (k - 1) * 0.2
            ax.vlines(x, g.lo95, g.hi95, color=colour, lw=0.7, zorder=2)
            ax.plot(
                x,
                g["mean"],
                color=colour,
                ls=ls,
                lw=0.8,
                marker="o",
                ms=2.6,
                mfc=face,
                mec=colour,
                mew=0.6,
                zorder=3,
            )
        ax.set(xlim=(0.4, 12.6), xticks=range(1, 13), ylim=ylim, yticks=ticks)
        ax.set_xticklabels(list("JFMAMJJASOND") if metric == "weekday_pct" else [])
        ax.set_ylabel(label, linespacing=1.0)
        ax.yaxis.set_label_coords(-8.4 / 64.5, 0.5)
    band_key(fig, 0.56)
    N.save(fig, "geography_seasons", data=d)


def band_key(fig, x):
    fig.legend(
        [Line2D([], [], color=c, ls=ls, lw=0.8, marker="o", ms=2.8, mfc=f, mec=c, mew=0.6) for c, ls, f in BANDS.values()],
        [f"{b} third" for b in BANDS], loc="lower center", bbox_to_anchor=(x, 0.0), ncol=3, frameon=False, borderpad=0, fontsize=F.TICK,
        columnspacing=1.4, handlelength=2.0, handletextpad=0.4,
    )  # fmt: skip


def adjusted():
    d = pd.read_csv(TABLES / "north_minus_south.csv")
    stages = {
        "observed": "as observed",
        "common_weather": "same weather",
        "common_service": "same mix\nof services",
        "common_weather_service": "same weather\nand services",
    }
    columns = (
        ("weekday_kw", "Power (kW)", (-110, 410), [0, 200, 400]),
        ("morning_peak_pct", "Morning peaks (points)", (-12, 22), [-10, 0, 10, 20]),
    )
    fig = F.figure(81.0, 50.0)
    for j, (metric, label, xlim, ticks) in enumerate(columns):
        g = d[d.metric.eq(metric)].set_index("stage")
        ax = F.axes_mm(fig, 18.5 + j * 32.5, 9.5, 28.5, 36.0)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        for i, k in enumerate(stages):
            row = g.loc[k]
            ax.hlines(i, row.lo95, row.hi95, color="#000000", lw=F.LW, zorder=2)
            ax.plot(row.estimate, i, "o", ms=4.0, color="#000000", zorder=3)
        ax.set(ylim=(3.5, -0.5), yticks=range(4), xlim=xlim, xticks=ticks)
        ax.set_yticklabels([] if j else stages.values(), linespacing=1.0)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(label, labelpad=1.5)
    fig.text(
        (18.5 + 30.5) / 81,
        49.5 / 50,
        "Northern minus southern third",
        ha="center",
        va="top",
        fontsize=LABEL,
    )
    N.save(
        fig,
        "geography_adjusted",
        data=d[d.metric.isin([c[0] for c in columns]) & d.stage.isin(stages)],
    )


def curves():
    d = pd.read_csv(TABLES / "profiles.csv").query("stage == 'observed'")
    fig = F.figure(168.0, 58.0)
    w, h = (168 - 11.5 - 1.5 - 2 * 7) / 3, 19.5
    for j, (b, (colour, _, _)) in enumerate(BANDS.items()):
        for i, day in enumerate(("weekday", "weekend")):
            ax = F.axes_mm(fig, 11.5 + j * (w + 7), 58 - 4.0 - h - i * (h + 4.0), w, h)
            N.style_axis(ax)
            for other, (c, ls, _) in BANDS.items():
                r = d[d.band.eq(other) & d.day.eq(day)].sort_values("slot")
                x = (r.slot + 0.5) / 2
                if other == b:
                    ax.fill_between(x, r.q25, r.q75, color=colour, alpha=0.25, lw=0, zorder=1)
                    ax.plot(x, r["median"], color=colour, lw=1.3, ls=ls, zorder=4)
                else:
                    ax.plot(x, r["median"], color=c, lw=0.6, ls=ls, zorder=3)
            ax.set(
                xlim=(0, 24), xticks=[0, 6, 12, 18, 24], ylim=(20, 200), yticks=[50, 100, 150, 200]
            )
            ax.set_xticklabels(["", "06:00", "12:00", "18:00", ""] if i else [])
            if not i:
                ax.text(
                    0,
                    1 + 0.8 / h,
                    f"{b.capitalize()} third",
                    transform=ax.transAxes,
                    va="bottom",
                    fontsize=LABEL,
                )
            if not j:
                ax.set_ylabel(f"{day.capitalize()}s (%)")
            if i:
                ax.set_xlabel("Local time", labelpad=1.5)
    fig.legend([Line2D([], [], color=c, ls=ls, lw=1.0) for c, ls, _ in BANDS.values()] + [Patch(fc="#BDBDBD", lw=0)],
               [f"{b} median" for b in BANDS] + ["middle half of sites"], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, borderpad=0,
               fontsize=F.TICK, columnspacing=1.8, handlelength=1.9)  # fmt: skip
    N.save(fig, "geography_curves", data=d)


def together():
    d = pd.read_csv(TABLES / "distance.csv").query("not common_service")
    order = ["0-50", "50-100", "100-150", "150-200", "200+"]
    assert d[d.metric.eq("calendar")].set_index("km").pairs[order].tolist() == [
        134,
        154,
        128,
        211,
        365,
    ]
    names = {
        "calendar": ("calendar removed", "#FFFFFF"),
        "weather": ("calendar and realised weather removed", "#000000"),
    }
    fig = F.figure(81.0, 60.0)
    x = np.arange(5)
    top = F.axes_mm(fig, 17.5, 41.5, 62.0, 17.0)
    low = F.axes_mm(fig, 17.5, 13.0, 62.0, 24.5)
    for ax in (top, low):
        N.style_axis(ax)
        ax.set(xlim=(-0.5, 4.5), xticks=x)
    r = d[d.metric.eq("air_temperature")].set_index("km").loc[order]
    top.vlines(x, r.lo95, r.hi95, color=N.TEMPERATURE["hot"], lw=F.LW, zorder=2)
    top.plot(x, r.estimate, "o", ms=4.0, color=N.TEMPERATURE["hot"], zorder=3)
    top.set(ylim=(0.83, 1.01), yticks=[0.85, 0.9, 0.95, 1.0])
    top.set_yticks([0.9, 1.0])
    top.set_xticklabels([])
    top.set_ylabel("Realised\ntemperature\ncorrelation", linespacing=1.0)
    for k, (m, (_, fc)) in enumerate(names.items()):
        r = d[d.metric.eq(m)].set_index("km").loc[order]
        at = x + (k - 0.5) * 0.2
        low.vlines(at, r.lo95, r.hi95, color="#000000", lw=F.LW, zorder=2)
        low.plot(at, r.estimate, "o", ms=4.0, mfc=fc, mec="#000000", mew=N.OPEN_EDGE, zorder=3)
    low.set(ylim=(0, 0.3), yticks=[0, 0.1, 0.2, 0.3])
    low.set_xticklabels(["<50", "50–<100", "100–<150", "150–<200", "≥200"])
    low.set_xlabel("Distance between sites (km)", labelpad=1.5)
    low.set_ylabel("Demand\ncorrelation", linespacing=1.0)
    for ax in (top, low):
        ax.yaxis.set_label_coords(-7.4 / 62.0, 0.5)
    fig.legend([Line2D([], [], ls="none", marker="o", ms=4.0, mfc=c, mec="#000000", mew=N.OPEN_EDGE) for _, c in names.values()], [n for n, _ in names.values()],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, borderpad=0, fontsize=F.TICK, handletextpad=0.2, columnspacing=1.4)  # fmt: skip
    N.save(fig, "geography_distance", data=d[d.metric.isin(["air_temperature", *names])])


if __name__ == "__main__":
    N.OUT = HERE / "out"
    where()
    seasons()
    curves()
    adjusted()
    together()
