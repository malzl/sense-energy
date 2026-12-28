"""Generate the Part I data plates from the study cohort and aggregate outputs."""

from datetime import timedelta
from textwrap import fill

import geopandas as gp
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cohort import DATA, OUT, cohort
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

from sense_energy.data.mobility import ATTRIBUTION

TITLE = "Forecasting electricity demand across English hospitals under varying weather and activity conditions"
INK = "#202c35"
BLUE = "#146991"
LIGHT = "#cee4ed"
ORANGE = "#bc531d"
PURPLE = "#70588d"
GOLD = "#bf8e1e"
GREY = "#62737d"
MID = "#a7b3b8"
RULE = "#dae0e3"
W, H = 595, 842
META = {
    "Creator": "Hospital electricity study",
    "Title": TITLE,
    "CreationDate": None,
    "ModDate": None,
}
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Liberation Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "lines.linewidth": 1.15,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.55,
        "grid.color": RULE,
        "grid.linewidth": 0.42,
        "figure.dpi": 120,
        "savefig.dpi": 170,
        "lines.solid_capstyle": "round",
    }
)


def data(name):
    return pd.read_csv(OUT / (name + ".csv"))


def ax(f, x, top, width, height):
    return f.add_axes((x / W, 1 - (top + height) / H, width / W, height / H))


def text(f, x, y, s, size=9, c=INK, **kw):
    return f.text(x / W, 1 - y / H, s, va="top", fontsize=size, color=c, **kw)


def panel(f, x, y, letter, name):
    text(f, x, y, letter, 10, weight="bold")
    text(f, x + 14, y, name, 10)


def line(f, y, x=38, end=557):
    f.add_artist(
        Line2D([x / W, end / W], [1 - y / H] * 2, transform=f.transFigure, lw=0.6, color=MID)
    )


def page(i, headline):
    f = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    text(f, 38, 24, headline, 16, fontfamily="Liberation Serif", linespacing=1.1)
    line(f, 70)
    line(f, 804)
    text(
        f,
        38,
        811,
        "Hospital electricity   /   Part I     •     Data and descriptive results",
        8,
        GREY,
    )
    text(f, 557, 811, str(i), 8, GREY, ha="right")
    return f


def legend(a, *args, **kwargs):
    a.legend(
        *args,
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        borderaxespad=0,
        columnspacing=1.65,
        ncol=4,
        **kwargs,
    )


def overview():
    days, roster, y, _, clock = cohort()
    f = page(
        1,
        "Forecasting electricity demand across English hospitals\nunder varying weather and activity conditions",
    )
    panel(f, 38, 83, "a", "77 clinical sites in 18 NHS trusts")
    geo = pd.read_parquet(DATA / "geo/sites_geo.parquet").set_index("site_code").loc[roster.site]
    places = (
        (geo[["eastings", "northings"]] / 10000)
        .round()
        .groupby(["eastings", "northings"])
        .size()
        .reset_index(name="sites")
    )
    assert len(places) == 48 and places.sites.sum() == 77
    g = gp.read_file(DATA / "geo/nhs_regions_en.geojson").to_crs(27700)
    g.geometry = g.geometry.simplify(650)
    a = ax(f, 33, 105, 227, 234)
    g.plot(ax=a, facecolor="#e6ebeb", edgecolor="white", linewidth=0.65)
    g.dissolve().boundary.plot(ax=a, color=MID, linewidth=0.32)
    a.scatter(
        places.eastings * 1e4,
        places.northings * 1e4,
        s=places.sites * 18,
        color=BLUE,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
        alpha=0.88,
    )
    a.set(xlim=(70000, 665000), ylim=(-12000, 675000))
    a.set_axis_off()
    hands = [
        a.scatter(
            [],
            [],
            s=n * 18,
            color=BLUE,
            edgecolor="white",
            lw=0.4,
            label=f"{n} site" + ("s" if n > 1 else ""),
        )
        for n in (1, 2, 5)
    ]
    a.legend(
        handles=hands,
        loc="upper left",
        bbox_to_anchor=(-0.01, 0.71),
        borderaxespad=0,
        labelspacing=0.8,
    )
    panel(f, 270, 83, "b", "From the extract to the study cohort")
    flow = data("selection")
    for i, rec in flow.iterrows():
        yy = 105 + 14 * i
        color = BLUE if i == 4 else "#a5b8bf"
        text(f, 284, yy, rec.step, 8.5)
        f.add_artist(
            mpl.patches.Rectangle(
                (414 / W, 1 - (yy + 7.5) / H), 107 * rec.sites / 284 / W, 6.2 / H, facecolor=color
            )
        )
        text(f, 547, yy, str(rec.sites), 8.5, ha="right")
    panel(f, 270, 193, "c", "Building size and electricity imports")
    e = pd.read_parquet(DATA / "interim/eric_2023_24_site.parquet")
    e = (
        e[e.site_code.isin(roster.site)]
        .set_index("site_code", verify_integrity=True)
        .reindex(roster.site)
    )
    ok = (days >= "2023-06-01") & (days < "2025-06-01") & ~clock
    kw = 2 * np.nanmean(y[ok], axis=(0, 1))
    a = ax(f, 318, 229, 227, 99)
    has = e.gia_m2.gt(0)
    for select, marker, col, face, label in [
        (e.chp_units.eq(0), "o", INK, INK, "Zero CHP units (46)"),
        (e.chp_units.gt(0), "o", INK, "white", "CHP present (11)"),
        (e.chp_units.isna(), "x", GREY, GREY, "Unknown (5)"),
    ]:
        k = (has & select).to_numpy()
        assert str(k.sum()) in label
        a.plot(
            e.gia_m2[k],
            kw[k],
            ls="",
            marker=marker,
            ms=4.4 if face == "white" else 3.75,
            mec=col,
            mfc=face,
            mew=0.7,
            label=label,
        )
    a.set(xscale="log", yscale="log", xlabel="Gross internal area (m²)", ylabel="Mean import (kW)")
    a.set_xlim(300, 215000)
    a.set_xticks([500, 2000, 10000, 50000, 150000])
    a.set_yticks([1, 10, 100, 1000])
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        axis.set_minor_locator(NullLocator())
    a.grid(axis="y")
    legend(a, fontsize=7.6)
    panel(f, 38, 371, "d", "Meter coverage and evaluation dates")
    monthly = data("monthly")
    x = pd.to_datetime(monthly.month + "-01")
    start = pd.Timestamp(days.min())
    end = pd.Timestamp(days.max().date() + timedelta(days=1))
    a = ax(f, 77, 406, 470, 72)
    xx = pd.DatetimeIndex([start, *x.iloc[1:], end])
    for k, color, label in [
        ("coverage_pct", BLUE, "Half hours"),
        ("complete_day_pct", ORANGE, "Complete days"),
    ]:
        a.stairs(monthly[k], xx, baseline=None, color=color, label=label, lw=1.15)
    a.set(xlim=(start, end), ylim=(40, 103), yticks=[50, 75, 100], ylabel="Coverage (%)")
    a.grid(axis="y")
    a.legend(ncol=2, loc="lower right", borderaxespad=0.25)
    for start_d, end_d, label, col in [
        ("2022-12-07", "2023-06-01", "History", "#e2e8ea"),
        ("2023-06-01", "2025-03-31", "Training", "#cde4ed"),
        ("2025-04-01", "2025-05-31", "Val.", "#f6ddad"),
        ("2025-06-01", "2026-05-09", "Test", "#e4dcef"),
    ]:
        a.axvspan(
            pd.Timestamp(start_d),
            pd.Timestamp(end_d),
            1.032,
            1.207,
            fc=col,
            clip_on=False,
            zorder=0,
        )
        a.text(
            pd.Timestamp(start_d) + (pd.Timestamp(end_d) - pd.Timestamp(start_d)) / 2,
            1.114,
            label,
            fontsize=7.6,
            transform=a.get_xaxis_transform(),
            ha="center",
            va="center",
        )
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    panel(f, 38, 511, "e", "Half-hourly profiles by clinical use")
    z = data("calendar_profiles")
    for n, (name, count) in enumerate(
        [("Acute", 11), ("Other inpatient", 26), ("Other clinical", 40)]
    ):
        a = ax(f, 77 + n * 163, 571, 144, 90)
        for key, color, ls in [
            ("Weekday", INK, "-"),
            ("Weekend", BLUE, "-"),
            ("Bank holiday", ORANGE, "--"),
        ]:
            p = z[(z.group == name) & (z.calendar == key)]
            a.plot((p.slot + 0.5) / 2, p["median"], color=color, ls=ls, label=key)
        a.set(
            xlim=(0, 24), ylim=(52, 151), xticks=[0, 6, 12, 18, 24], yticks=[60, 80, 100, 120, 140]
        )
        a.set_title(f"{name} ({count})", fontsize=9, pad=6)
        a.grid(axis="y")
        if n == 0:
            a.set_ylabel("Weekday mean (%)")
            a.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.31), ncol=3, frameon=False)
        else:
            a.tick_params(labelleft=False)
        if n == 1:
            a.set_xlabel("Local time (h)")
    text(f, 38, 707, "Figure 1   The clinical electricity panel", 10, weight="bold")
    text(
        f,
        38,
        725,
        fill(
            "Locations are rounded to 10 km. We retained 84 meters at sites with at least 85% training coverage and positive median imports. The area comparison uses 62 sites in the 2023/24 estates return. Open circles indicate combined heat and power (CHP). Coverage spans 7 December 2022 to 8 May 2026, excluding clock changes. Profiles show median grid imports across sites on complete days from June 2023 to May 2025, relative to each site’s ordinary weekday mean.",
            123,
        ),
        8.7,
        linespacing=1.22,
    )
    text(
        f,
        38,
        788,
        "NHS England regions, January 2024. Source ONS. Contains OS data © Crown copyright and database right.",
        7.4,
        GREY,
    )
    return f


def linked():
    f = page(2, "Electricity, visits and local weather around a bank holiday")
    h = data("fortnight_profiles")
    d = data("activity_fortnight")
    n = d.sites.iloc[0]
    assert n == 15 and d.sites.eq(n).all()
    text(
        f,
        38,
        49,
        "20 May to 2 June 2024   /   The same 15 clinical sites contribute on every date.",
        9,
        GREY,
    )
    panel(f, 38, 84, "a", "Half-hourly imports")
    panel(f, 38, 224, "b", "Estimated daily visits")
    panel(f, 38, 323, "c", "Forecast daily mean air temperature")
    panel(f, 38, 412, "d", "Forecast daily net solar energy at the surface")
    group = []
    for pos, height in [(109, 102), (244, 67), (343, 56), (432, 58)]:
        a = ax(f, 86, pos, 465, height)
        for i in [5, 6, 12, 13]:
            a.axvspan(i, i + 1, fc="#e9eef0", zorder=-5)
        a.axvspan(7, 8, fc="#f9e3ce", zorder=-4)
        a.grid(axis="y")
        a.set(xlim=(0, 14), xticks=[])
        group.append(a)
    for x, label, col in [
        (6, "Weekend", GREY),
        (7.5, "Bank holiday", ORANGE),
        (13, "Weekend", GREY),
    ]:
        group[0].text(
            x,
            1.025,
            label,
            transform=group[0].get_xaxis_transform(),
            ha="center",
            fontsize=7.5,
            color=col,
        )
    x = (np.arange(len(h)) + 0.5) / 48
    a = group[0]
    a.fill_between(x, h.lower, h.upper, color=LIGHT)
    a.plot(x, h["median"], color=BLUE)
    a.set(ylabel="Weekday mean (%)", ylim=(40, 175), yticks=[50, 75, 100, 125, 150])
    a = group[1]
    x = np.arange(len(d)) + 0.5
    a.bar(x, d.visits, width=0.59, color=PURPLE)
    a.set(ylim=(0, 140), yticks=[0, 50, 100], ylabel="Weekday\nmean (%)")
    a = group[2]
    a.plot(x, d.temperature_c, color=ORANGE, marker="o", ms=3.7)
    a.set(ylabel="°C", ylim=(10.9, 14.2), yticks=[11, 12, 13, 14])
    a = group[3]
    a.bar(x, d.net_solar_kwh_m2, color=GOLD, width=0.59)
    a.set(ylabel="kWh/m²", ylim=(0, 6.7), yticks=[0, 2, 4, 6])
    a.set_xticks(
        x,
        [
            f"{x.day} {x.strftime('%b')}" if x.day in [20, 1] else str(x.day)
            for x in pd.to_datetime(d.date)
        ],
    )
    panel(f, 38, 523, "e", "Day of the week across all 23 linked sites in 2024")
    a = ax(f, 86, 554, 465, 99)
    p = data("activity_calendar")
    a.axhline(100, lw=0.6, c=MID, ls="--")
    a.axvspan(4.5, 6.5, color="#edf1f3")
    for dx, key, c in [(-0.09, "Imports", BLUE), (0.09, "Visits", PURPLE)]:
        b = p[(p.metric == key) & (p.group != "Holiday")]
        x = np.arange(7) + dx
        a.vlines(x, b.lower, b.upper, color=c, lw=1.5)
        a.scatter(x, b["median"], color=c, s=22, label=key, zorder=4)
    a.set_xticks(np.arange(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    a.set(
        xlim=(-0.5, 6.5), ylim=(32, 120), yticks=[40, 60, 80, 100, 120], ylabel="Weekday mean (%)"
    )
    a.legend(ncol=2, loc="lower left")
    text(
        f,
        38,
        685,
        "Figure 2   Visits fell more than electricity imports at weekends",
        10,
        weight="bold",
    )
    text(
        f,
        38,
        703,
        fill(
            "Medians across sites. The band in a and bars in e span the middle half of sites. Each series in a, b and e uses its own site's 2024 ordinary weekday mean. Weather comes from the previous day's 00 UTC ECMWF control forecast. Net solar energy allows for reflection. The weekly comparison uses 7,691 matched site-days excluding holidays and clock changes. Median weekend reductions were 44.6% for visits and 14.3% for daily imports.",
            121,
        ),
        8.6,
        linespacing=1.26,
    )
    text(f, 38, 762, fill(ATTRIBUTION, 147), 7.2, GREY, linespacing=1.18)
    return f


def weather():
    f = page(3, "Seasonal demand and day-ahead weather forecasts")
    text(
        f,
        38,
        49,
        "Daily electricity imports and local forecasts at the 77 clinical sites.",
        9,
        GREY,
    )
    panel(f, 38, 84, "a", "Weekday imports by month")
    panel(f, 310, 84, "b", "Temperature and incident sunlight")
    z = data("seasonality")
    assert z.sites.eq(77).all()
    a = ax(f, 77, 118, 195, 148)
    a.axhline(100, lw=0.6, c=MID, ls="--")
    a.fill_between(z.month, z.lower, z.upper, color=LIGHT)
    a.plot(z.month, z["median"], color=BLUE, marker="o", ms=3.5)
    a.set(
        xlim=(0.65, 12.35),
        ylim=(75, 130),
        yticks=[80, 90, 100, 110, 120, 130],
        ylabel="Weekday mean (%)",
    )
    a.set_xticks(np.arange(1, 13), list("JFMAMJJASOND"))
    a.set_xlabel("Month")
    a.grid(axis="y")
    z = data("summer_weather")
    a = ax(f, 350, 118, 197, 148)
    for yr, col, mark, fc in [(2024, BLUE, "o", "none"), (2025, ORANGE, "o", ORANGE)]:
        sub = z[z.date.str.startswith(str(yr))]
        assert len(sub) == 92
        a.scatter(
            sub.temperature_c,
            sub.downward_kwh_m2,
            s=14,
            edgecolor=col,
            linewidths=0.65,
            facecolors=fc,
            marker=mark,
            alpha=0.78,
            label=f"Summer {yr}",
        )
    a.set(
        xlim=(10.5, 26.8),
        ylim=(1.9, 8.05),
        xticks=[12, 15, 18, 21, 24],
        yticks=[2, 4, 6, 8],
        xlabel="Air temperature (°C)",
        ylabel="Downward solar energy (kWh/m²)",
    )
    a.grid(axis="y")
    legend(a)
    panel(f, 38, 327, "c", "Within-site correlations between forecast weather and daily imports")
    a = ax(f, 145, 388, 401, 232)
    tab = data("weather_associations")
    fields = [
        "temperature_c",
        "net_solar_kwh_m2",
        "humidity_pct",
        "wind_ms",
        "rain_log",
        "cloud_pct",
    ]
    names = [
        "Air temperature",
        "Net solar energy",
        "Relative humidity",
        "Wind speed",
        "Precipitation",
        "Cloud cover",
    ]
    a.axvline(0, color=MID, lw=0.8)
    for y in [0.5, 2.5, 4.5]:
        a.axhspan(y, y + 1, color="#f1f5f6", zorder=-5)
    for mode, offset, c, shape, label in [
        ("raw", -0.22, GREY, "o", "Unadjusted"),
        ("calendar", 0, BLUE, "o", "Calendar"),
        ("calendar and temperature", 0.22, ORANGE, "D", "Calendar and temperature"),
    ]:
        p = tab[(tab.group == "All") & (tab.adjustment == mode)].set_index("variable")
        assert p.days.eq(36961).all() and p.sites.eq(77).all()
        yy = np.array([fields.index(key) for key in p.index]) + offset
        a.hlines(yy, p.lower, p.upper, lw=1.35, color=c)
        a.scatter(
            p["median"],
            yy,
            s=20,
            marker=shape,
            facecolor=c,
            edgecolor="white",
            lw=0.4,
            zorder=3,
            label=label,
        )
    a.set(
        ylim=(5.48, -0.48),
        xlim=(-0.72, 0.52),
        xticks=np.arange(-6, 5, 2) / 10,
        xlabel="Correlation with daily grid imports",
    )
    a.set_yticks(range(6), names)
    a.tick_params(axis="y", length=0, pad=8)
    a.spines["left"].set_visible(False)
    a.grid(axis="x")
    legend(a)
    text(
        f,
        38,
        673,
        "Figure 3   Weather associations change with calendar and temperature adjustment",
        10,
        weight="bold",
    )
    text(
        f,
        38,
        692,
        fill(
            "Panels a and c use ordinary weekdays from June 2023 to May 2025. Markers show the median across sites. The band and horizontal lines span the middle half. In a, each site is scaled by its own weekday mean. In b, each point is one June–August day. We average each of 51 forecast members across sites for 07:00–19:00 BST and plot the ensemble medians. Panel c uses 36,961 site-days. We compare the same weekdays within each month and year, then remove a quadratic temperature fit from both series. Precipitation uses log(1 + mm). Net solar energy in c accounts for reflection. These correlations do not measure forecast skill.",
            122,
        ),
        8.6,
        linespacing=1.25,
    )
    text(
        f,
        38,
        785,
        "Forecasts from ECMWF Open Data and TIGGE. TIGGE forecasts © ECMWF, CC BY-NC 4.0.",
        7.4,
        GREY,
    )
    return f


def seasonal():
    f = page(4, "Warmer forecasts and the daily shape of electricity imports")
    text(
        f,
        38,
        49,
        "Ordinary weekdays in June–August 2023 and 2024 and December–February 2023/24 and 2024/25.",
        9,
        GREY,
    )
    names = ["Acute", "Other inpatient", "Other clinical"]
    tab = data("seasonal_slopes")
    tab = tab[(tab.period == "Pooled") & (tab.adjustment == "Calendar")]
    p = data("seasonal_profiles")
    panel(f, 38, 84, "a", "Daily import per degree of forecast temperature")
    seasons = [("Winter", BLUE), ("Summer", ORANGE)]
    a = ax(f, 135, 125, 373, 108)
    a.axvline(0, color=GREY, lw=0.6)
    for k, (s, c) in enumerate(seasons):
        sub = tab[tab.season == s].set_index("group").loc[names]
        y = np.arange(3) + 0.15 * (2 * k - 1)
        a.hlines(y, sub.lower, sub.upper, colors=c, lw=1.5)
        a.scatter(sub["median"], y, color=c, s=22, label=s, zorder=3)
        for i, med in enumerate(sub["median"]):
            a.text(
                1.03,
                y[i],
                f"{med:+.2f}".replace("-", "−"),
                transform=a.get_yaxis_transform(),
                va="center",
                color=c,
                fontsize=8,
            )
    a.set(
        xlim=(-2.95, 3.8),
        ylim=(2.5, -0.5),
        xticks=[-2, -1, 0, 1, 2, 3],
        xlabel="Daily slope (% per °C)",
    )
    a.set_yticks(range(3), names)
    a.tick_params(axis="y", length=0, pad=8)
    a.spines["left"].set_visible(False)
    a.grid(axis="x")
    legend(a)
    panel(f, 38, 286, "b", "Half-hourly imports and the forecast daily mean temperature")
    for k, (s, c) in enumerate(reversed(seasons)):
        for j, g in enumerate(names):
            a = ax(f, 79 + 162 * j, 336 + k * 108, 141, 90)
            b = p[(p.season == s) & (p.group == g) & (p.adjustment == "Calendar")]
            x = (b.slot + 0.5) / 2
            a.fill_between(x, b.lower, b.upper, color=c, alpha=0.17, linewidth=0)
            a.axhline(0, c=MID, lw=0.7)
            a.plot(x, b["median"], color=c, lw=1.25)
            a.set(
                xlim=(0, 24), ylim=(-3.6, 5.25), xticks=[0, 6, 12, 18, 24], yticks=[-3, -1, 1, 3, 5]
            )
            if not k:
                a.set_title(g, fontsize=9, pad=6)
                a.tick_params(labelbottom=False)
            if k and j == 1:
                a.set_xlabel("Local time (h)")
            if not j:
                a.set_ylabel("Slope (% per °C)")
            else:
                a.tick_params(labelleft=False)
            a.text(
                0.045,
                0.86,
                f"{s}  ·  {b.sites.iloc[0]} sites",
                fontsize=7.6,
                transform=a.transAxes,
                color=c,
            )
    panel(f, 38, 579, "c", "Sign of the daily slope across two summers")
    both = data("seasonal_repeat")
    both = (
        both[(both.season == "Summer") & (both.adjustment == "Calendar")]
        .set_index("group")
        .loc[names]
    )
    a = ax(f, 135, 614, 416, 68)
    left = np.zeros(3)
    for val, col, label in [
        (both.positive_both, ORANGE, "Both summers"),
        (both.sites - both.positive_both - both.negative_both, "#dae3e6", "One summer"),
        (both.negative_both, BLUE, "Neither summer"),
    ]:
        w = 100 * val.to_numpy() / both.sites.to_numpy()
        a.barh(np.arange(3), w, left=left, color=col, label=label, height=0.7)
        for j, num in enumerate(val):
            if num:
                a.text(
                    left[j] + w[j] / 2,
                    j,
                    str(num),
                    color=INK if col == "#dae3e6" else "white",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                )
        left += w
    np.testing.assert_allclose(left, 100.0)
    a.set(xlim=(0, 100), ylim=(2.5, -0.5), xticks=[])
    a.set_yticks(range(3), names)
    a.tick_params(axis="y", length=0, pad=8)
    for s in a.spines.values():
        s.set_visible(False)
    legend(a)
    text(
        f,
        38,
        704,
        "Figure 4   The summer association varies across sites and between years",
        10,
        weight="bold",
    )
    text(
        f,
        38,
        722,
        fill(
            "For each site we compare the same weekdays within a month and year. A slope expresses the difference in imports associated with a 1°C warmer forecast, as a percentage of the seasonal mean for that site and time period. Panels a and b show medians and the middle half of sites. Panel c shows counts for sites with at least 30 comparable days in each summer. These descriptive slopes do not estimate the effect of extreme heat.",
            121,
        ),
        8.6,
        linespacing=1.25,
    )
    text(f, 38, 785, "Temperature forecasts from TIGGE © ECMWF, CC BY-NC 4.0.", 7.4, GREY)
    return f


def draw():
    with PdfPages(OUT / "part1.pdf", metadata=META) as pages:
        for i, plot in enumerate([overview, linked, weather, seasonal], 1):
            fig = plot()
            pages.savefig(fig)
            fig.savefig(OUT / f"figure{i}.pdf", metadata=META)
            plt.close(fig)


if __name__ == "__main__":
    draw()
