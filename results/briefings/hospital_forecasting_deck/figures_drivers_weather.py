"""Weather resolution and humidity: four hypotheses, stated before the tests (drivers study,
2026-12-09). The tests run in code/scripts/drivers/weather/resolution_tests.py; this script only
draws their frozen outputs.

H1  Better fit. Daily site import is fitted better out of sample with CERRA (5.5 km) daily mean
    temperature than with ERA5 (31 km). Per-site regression on heating and cooling degree-days,
    weekday, bank-holiday and Christmas terms; fit December 2022 to May 2025, test June 2025 to
    May 2026. Change in test RMSE, CERRA against ERA5, in % for each site, averaged.
H2  Urban heat. The CERRA-minus-ERA5 offset rises with population density, most at night and
    on hot days. Slope per doubling of density.
H3  Hot-day classes. Scored test site-days that change hot or cold class between ERA5 and CERRA,
    and the hot-day and cold-day extra error of Chronos-3 Large under each class set.
H4  Humidity. On hot days, import above the temperature fit rises with dew point where much
    floor is cooled or ventilated, and not elsewhere.

95% intervals: 3,999 draws of whole trusts (H1 also whole test weeks, H2, H3), Driscoll-Kraay
standard errors over days (H4). Writes figures/drivers_weather_explain.pdf,
figures/drivers_weather_fit.pdf, figures/drivers_weather_classes.pdf and
drivers_weather_values.tex (macros \\Dw...); the plotted data go to
results/experiments/drivers/weather/figure_*.csv.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402

style = fx.style
ROOT = HERE.parents[2]
RES = ROOT / "results/experiments/drivers/weather"
VALUES = {}
CERRA_COLOR = style.BLUE
ERA5_COLOR = style.MID_GREY
LAND_COLOR = style.ASH
NONE_COLOR = style.ORANGE
MINUS = "−"


def value(name, text):
    assert name.isalpha(), name
    VALUES["Dw" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def tex_num(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:.{digits}f}".replace("-", "$-$")


def load():
    h1 = pd.read_csv(RES / "h1_rmse.csv")
    h2 = pd.read_csv(RES / "h2_offset_slopes.csv")
    s2 = pd.read_csv(RES / "h2_site_offsets.csv")
    c2 = pd.read_csv(RES / "h2_offset_by_class.csv")
    h3 = pd.read_csv(RES / "h3_extra_error.csv")
    h4 = pd.read_csv(RES / "h4_humidity.csv")
    summary = json.loads((RES / "summary.json").read_text())
    return h1, h2, s2, c2, h3, h4, summary


def h1_row(h1, role, subset, demeaned=False):
    r = h1[(h1.role == role) & (h1.subset == subset) & (h1.demeaned == demeaned)]
    assert len(r) == 1, (role, subset, demeaned)
    return r.iloc[0]


def h2_row(h2, pair, outcome, scope="all 134 sites"):
    r = h2[(h2.pair == pair) & (h2.outcome == outcome) & (h2.scope == scope)]
    assert len(r) == 1, (pair, outcome, scope)
    return r.iloc[0]


def h4_row(h4, spec, term):
    r = h4[(h4.spec == spec) & (h4.term == term)]
    assert len(r) == 1, (spec, term)
    return r.iloc[0]


CERRA_PAIR = "CERRA minus ERA5 3-hourly"
LAND_PAIR = "ERA5-Land minus ERA5 3-hourly"
H4_PRIMARY = "primary: ERA5 dew point, hot days"
H4_SPECS = {
    "primary: ERA5 dew point, hot days": "Hot days, ERA5 dew point",
    "CERRA dew point, CERRA hot days": "Hot days, CERRA dew point",
    "split: hot days 2023 and 2024": "Hot days, 2023 and 2024",
    "split: hot days 2025": "Hot days, 2025",
    "placebo: mild days 12 to 18 C": "Mild days (placebo)",
}
SUBSETS = {
    "all days": "All test days",
    "hot days": "Hot days",
    "cold days": "Cold days",
    "major conurbation": "Major conurbation",
    "city and town": "City and town",
    "rural": "Rural",
}


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def explain(h1, h3s, h4, summary):
    fig = fx.new_figure()
    n1 = h1_row(h1, "primary", "all days")
    n4 = h4_row(h4, H4_PRIMARY, "dew point at no cooled floor")
    blocks = [
        (
            "H1   Finer grid, better fit",
            "Hypothesis: daily import is fitted\nbetter out of sample with CERRA\n(5.5 km) than with ERA5 (31 km).",
            "Data: daily mean temperature of each\nsource at the site's grid point;\nCERRA analyses every 3 hours.",
            f"Test: {int(n1.sites)} sites; heating and cooling\ndegree-days, weekday, holidays.\nFit to May 2025, test the next year.",
        ),
        (
            "H2   Urban heat",
            "Hypothesis: CERRA is warmer than\nERA5 at dense sites, most at night\nand on hot days.",
            "Data: CERRA minus ERA5 at 00 and\n03 UTC (night) and 12 and 15 UTC\n(day); population density.",
            "Test: slope for each doubling of\ndensity. Placebo: ERA5-Land, which\nhas no urban surface scheme.",
        ),
        (
            "H3   Hot and cold classes",
            "Hypothesis: the finer grid moves\ntest days between classes and\nchanges the extra error.",
            "Data: hot is daily mean 18 °C or\nmore, cold 5 °C or less; scored\ntest days of Chronos-3 Large.",
            f"Test: {h3s.get('site_days', 0):,} site-days; hot-day and\ncold-day minus mild-day error\nunder each class set.",
        ),
        (
            "H4   Humidity on hot days",
            "Hypothesis: on hot days import\nabove the temperature fit rises with\ndew point where floor is cooled.",
            "Data: ERA5 dew point (CERRA from\nrelative humidity); certificate share\nof floor cooled or ventilated.",
            f"Test: {int(n4.site_days):,} hot site-days, {int(n4.sites)} sites\nwithout CHP; temperature, sun and\nsite-month effects held fixed.",
        ),
    ]
    for i, (head, *lines) in enumerate(blocks):
        x = 0.005 + i * 0.25
        fig.text(x, 0.96, head, weight="bold", fontsize=6.9, va="top")
        y = 0.80
        for text in lines:
            fig.text(x, y, text, fontsize=6.0, va="top", linespacing=1.35)
            y -= 0.255
    fx.save(fig, "drivers_weather_explain", "Weather resolution and humidity: four hypotheses")


def _ci_rows(ax, labels, series, xlabel):
    """Point and 95% interval for each row; ``series`` holds (name, colour, est, lo, hi)."""
    k = len(series)
    offsets = np.linspace(-0.16, 0.16, k) if k > 1 else [0.0]
    for (name, color, est, lo, hi), off in zip(series, offsets, strict=True):
        ypos = np.arange(len(labels)) + off
        ax.errorbar(
            est,
            ypos,
            xerr=[np.asarray(est) - np.asarray(lo), np.asarray(hi) - np.asarray(est)],
            fmt="o",
            ms=3.0,
            color=color,
            ecolor=color,
            elinewidth=0.9,
            capsize=0,
            label=name,
        )
    ax.axvline(0, color=style.ASH, lw=0.6, ls="--")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)


def legend_under(fig, ax, x_center, reverse=False, **kw):
    """Legend centred under one panel, inside the figure."""
    h, lab = ax.get_legend_handles_labels()
    if reverse:
        h, lab = h[::-1], lab[::-1]
    fig.legend(
        h,
        lab,
        loc="lower center",
        bbox_to_anchor=(x_center, -0.01),
        ncol=len(h),
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.2,
        handletextpad=0.4,
        **kw,
    )


def fit_figure(h1, s2, h2):
    fig = fx.new_figure()
    # a: H1 change in test RMSE
    ax = fig.add_axes([0.135, 0.30, 0.33, 0.56])
    labels = list(SUBSETS.values())
    series, rows = [], []
    for role, name, color in (
        ("primary", "CERRA", CERRA_COLOR),
        ("ERA5-Land", "ERA5-Land", LAND_COLOR),
    ):
        r = [h1_row(h1, role, s) for s in SUBSETS]
        series.append(
            (
                name,
                color,
                [x.change_pct for x in r],
                [x.trust_lo for x in r],
                [x.trust_hi for x in r],
            )
        )
        rows += [
            dict(
                source=name,
                subset=s,
                change_pct=x.change_pct,
                lo=x.trust_lo,
                hi=x.trust_hi,
                sites=x.sites,
                site_days=x.site_days,
            )
            for s, x in zip(SUBSETS, r, strict=True)
        ]
    _ci_rows(ax, labels, series, "Change in test RMSE against ERA5 (%)")
    legend_under(fig, ax, 0.30)
    fx.heading(fig, 0.005, "a   Daily import fitted with a finer thermometer")
    pd.DataFrame(rows).to_csv(RES / "figure_fit_a.csv", index=False)

    # b: H2 night offset against density
    ax = fig.add_axes([0.585, 0.30, 0.38, 0.56])
    rows = []
    for pair, name, color in (
        (LAND_PAIR, "ERA5-Land", LAND_COLOR),
        (CERRA_PAIR, "CERRA", CERRA_COLOR),
    ):
        d = s2[s2.pair.eq(pair)].dropna(subset=["night", "density_km2"])
        ax.scatter(d.density_km2, d.night, s=8, color=color, alpha=0.75, lw=0, label=name)
        r = h2_row(h2, pair, "night")
        xs = np.linspace(np.log2(d.density_km2.min()), np.log2(d.density_km2.max()), 20)
        b0 = d.night.mean() - r.slope * np.log2(d.density_km2).mean()
        ax.plot(2**xs, b0 + r.slope * xs, color=color, lw=0.9)
        rows.append(d[["night", "density_km2", "urban"]].assign(source=name))
    ax.set_xscale("log")
    ax.axhline(0, color=style.ASH, lw=0.6, ls="--")
    ax.set_xlabel("Population density around the site (people per km²)")
    ax.set_ylabel("Night offset against ERA5 (°C)")
    ax.grid(axis="y")
    legend_under(fig, ax, 0.775, reverse=True, markerscale=1.5)
    fx.heading(fig, 0.51, "b   Night temperature against ERA5, 00 and 03 UTC")
    pd.concat(rows).to_csv(RES / "figure_fit_b.csv", index=False)
    fx.save(fig, "drivers_weather_fit", "CERRA against ERA5: import fit and urban offset")


def classes_figure(h3, h4):
    fig = fx.new_figure()
    # a: H3 extra error under each class set
    ax = fig.add_axes([0.10, 0.30, 0.355, 0.56])
    rows = []
    for j, cls in enumerate(("hot", "cold")):
        for k, (classes, color) in enumerate((("ERA5", ERA5_COLOR), ("CERRA", CERRA_COLOR))):
            r = h3[(h3.cls == cls) & (h3.classes == classes)].iloc[0]
            x = j + (k - 0.5) * 0.3
            ax.errorbar(
                x,
                r.extra,
                yerr=[[r.extra - r.lo], [r.hi - r.extra]],
                fmt="o",
                ms=3.0,
                color=color,
                elinewidth=0.9,
                capsize=0,
                label=f"{classes} classes" if j == 0 else None,
            )
            rows.append(dict(cls=cls, classes=classes, extra=r.extra, lo=r.lo, hi=r.hi))
    ax.set_xticks([0, 1], ["Hot days", "Cold days"])
    ax.set_xlim(-0.6, 1.6)
    ax.axhline(0, color=style.ASH, lw=0.6, ls="--")
    ax.set_ylabel("Extra error, hot or cold\nminus mild (points)")
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)
    legend_under(fig, ax, 0.265)
    fx.heading(fig, 0.005, "a   Chronos-3 Large: hot-day and cold-day extra error")
    pd.DataFrame(rows).to_csv(RES / "figure_classes_a.csv", index=False)

    # b: H4 dew point slopes at no and at all floor cooled
    ax = fig.add_axes([0.665, 0.30, 0.30, 0.56])
    labels = list(H4_SPECS.values())
    series, rows = [], []
    for term, name, color in (
        ("dew point at no cooled floor", "No floor cooled", NONE_COLOR),
        ("dew point at all floor cooled", "All floor cooled", CERRA_COLOR),
    ):
        r = [h4_row(h4, s, term) for s in H4_SPECS]
        series.append((name, color, [x.estimate for x in r], [x.lo for x in r], [x.hi for x in r]))
        rows += [
            dict(spec=s, term=term, estimate=x.estimate, lo=x.lo, hi=x.hi)
            for s, x in zip(H4_SPECS, r, strict=True)
        ]
    _ci_rows(ax, labels, series, "Import above the fit, each 1 °C dew point (%)")
    legend_under(fig, ax, 0.815)
    fx.heading(fig, 0.51, "b   Humidity: import above the temperature fit")
    pd.DataFrame(rows).to_csv(RES / "figure_classes_b.csv", index=False)
    fx.save(fig, "drivers_weather_classes", "Hot-day classes and humidity")


# ------------------------------------------------------------------------------------------
# Slide values
# ------------------------------------------------------------------------------------------


def values(h1, h2, c2, h3, h4, summary):
    def put_ci(tag, est, lo, hi, digits=1):
        value(tag, tex_signed(est, digits))
        value(tag + "Lo", tex_signed(lo, digits))
        value(tag + "Hi", tex_signed(hi, digits))

    for tag, role, subset in (
        ("All", "primary", "all days"),
        ("Hot", "primary", "hot days"),
        ("Cold", "primary", "cold days"),
        ("Conurb", "primary", "major conurbation"),
        ("Town", "primary", "city and town"),
        ("Rural", "primary", "rural"),
        ("Like", "like for like", "all days"),
        ("LikeHot", "like for like", "hot days"),
        ("Land", "ERA5-Land", "all days"),
        ("LandHot", "ERA5-Land", "hot days"),
        ("BaseAll", "cooling base 15.5", "all days"),
        ("BaseHot", "cooling base 15.5", "hot days"),
    ):
        r = h1_row(h1, role, subset)
        put_ci(tag + "Change", r.change_pct, r.trust_lo, r.trust_hi)
        value(tag + "WeekLo", tex_signed(r.week_lo))
        value(tag + "WeekHi", tex_signed(r.week_hi))
        value(tag + "Better", f"{100 * r.share_sites_better:.0f}")
        value(tag + "Sites", f"{int(r.sites)}")
    r = h1_row(h1, "primary", "all days", demeaned=True)
    put_ci("ShiftChange", r.change_pct, r.trust_lo, r.trust_hi)
    r = h1_row(h1, "primary", "hot days", demeaned=True)
    put_ci("ShiftHotChange", r.change_pct, r.trust_lo, r.trust_hi)
    r = h1_row(h1, "primary", "all days")
    value("Trusts", f"{int(r.trusts)}")
    value("TestSiteDays", f"{int(r.site_days):,}")
    value("RmseMedian", tex_num(r.rmse_a_kw_median))
    counts = summary.get("h1_counts", {})
    value("HotSiteDays", f"{counts.get('hot_site_days', 0):,}")
    value("ColdSiteDays", f"{counts.get('cold_site_days', 0):,}")

    for tag, pair, outcome in (
        ("Night", CERRA_PAIR, "night"),
        ("Day", CERRA_PAIR, "day"),
        ("Mean", CERRA_PAIR, "all"),
        ("HotNight", CERRA_PAIR, "night hot"),
        ("NightDay", CERRA_PAIR, "night minus day"),
        ("NightDayHot", CERRA_PAIR, "night minus day hot"),
        ("LandNight", LAND_PAIR, "night"),
        ("LandNightDay", LAND_PAIR, "night minus day"),
    ):
        r = h2_row(h2, pair, outcome)
        put_ci(tag + "Slope", r.slope, r.lo, r.hi, 2)
    r = h2_row(h2, CERRA_PAIR, "night")
    value("OffsetSites", f"{int(r.n)}")
    value("OffsetTrusts", f"{int(r.trusts)}")
    cc = c2[c2.pair.eq(CERRA_PAIR)].set_index(["offset", "urban"])["mean"]
    for tag, urban in (
        ("Conurb", "major conurbation"),
        ("Town", "city and town"),
        ("Rural", "rural"),
    ):
        value("NightOffset" + tag, tex_signed(cc[("night", urban)], 2))
        value("DayOffset" + tag, tex_signed(cc[("day", urban)], 2))
        value("MeanOffset" + tag, tex_signed(cc[("all", urban)], 2))

    s3 = summary.get("h3", {})
    for k in ("hot", "cold"):
        K = k.capitalize()
        value(K + "Era", f"{s3[k + '_era5']:,}")
        value(K + "Cerra", f"{s3[k + '_cerra']:,}")
        value(K + "EraOnly", f"{s3[k + '_era5_only']:,}")
        value(K + "CerraOnly", f"{s3[k + '_cerra_only']:,}")
        value(K + "Changed", f"{s3[k + '_changed']:,}")
        value(K + "ChangedPct", f"{s3[k + '_changed_pct']:.1f}")
        for classes, tag in (("ERA5", "Era"), ("CERRA", "Cerra"), ("CERRA minus ERA5", "Diff")):
            r = h3[(h3.cls == k) & (h3.classes == classes)].iloc[0]
            put_ci(K + "Extra" + tag, r.extra, r.lo, r.hi)
        r = h3[(h3.cls == k) & (h3.classes == "CERRA minus ERA5")].iloc[0]
        value(K + "ExtraSites", f"{int(r.sites)}")
    for k in ("hot", "cold"):
        r = h3[(h3.cls == k) & (h3.classes == "pooled CERRA minus ERA5")].iloc[0]
        put_ci(k.capitalize() + "PooledDiff", r.extra, r.lo, r.hi)
    value("HotSampling", f"{s3['hot_changed_sampling_only']}")
    value("ColdSampling", f"{s3['cold_changed_sampling_only']}")
    value("ScoredSiteDays", f"{s3['site_days']:,}")
    value("ScoredSites", f"{s3['sites']}")
    value("ScoredDates", f"{s3['dates']}")
    value("AnyChanged", f"{s3['any_class_changed']:,}")

    for tag, spec in (
        ("Dew", H4_PRIMARY),
        ("DewCerra", "CERRA dew point, CERRA hot days"),
        ("DewMild", "placebo: mild days 12 to 18 C"),
        ("DewEarly", "split: hot days 2023 and 2024"),
        ("DewLate", "split: hot days 2025"),
        ("DewChp", "all sites incl. CHP, hot days"),
    ):
        for term, t in (
            ("dew point at no cooled floor", "None"),
            ("dew point at all floor cooled", "Cooled"),
            ("extra per unit cooled share", "Inter"),
        ):
            r = h4_row(h4, spec, term)
            put_ci(tag + t, r.estimate, r.lo, r.hi, 2)
    r = h4_row(h4, H4_PRIMARY, "dew point at no cooled floor")
    value("DewSites", f"{int(r.sites)}")
    value("DewSiteDays", f"{int(r.site_days):,}")
    value("DewDates", f"{int(r.dates)}")

    cerra = summary.get("cerra", {})
    value("CerraTiles", f"{cerra['tiles']}")
    value("CerraMb", f"{cerra['mb_downloaded']:.0f}")
    value("CerraMinutes", f"{cerra['minutes']:.0f}")
    value("CerraKm", f"{cerra['median_distance_km']:.1f}")
    value("CerraKmMax", f"{cerra['max_distance_km']:.1f}")
    nat = summary.get("native_check", {})
    if nat:
        value("NativeMae", f"{nat['mae_c']:.2f}")
        value("NativeBias", tex_signed(nat["bias_c"], 2))
        value("NativeDailyMae", f"{nat['daily_mean_mae_c']:.2f}")
        value("NativeSiteMax", f"{nat['site_bias_abs_max_c']:.2f}")
        value("NativeSites", f"{nat['sites']}")
        put_ci(
            "NativeNightSlope",
            nat["night_slope_native"],
            nat["night_slope_native_lo"],
            nat["night_slope_native_hi"],
            2,
        )
        put_ci(
            "RegridNightSlope",
            nat["night_slope_regridded"],
            nat["night_slope_regridded_lo"],
            nat["night_slope_regridded_hi"],
            2,
        )
    al = summary.get("alignment", {})
    value("AlignMax", f"{al.get('max_abs_difference', float('nan')):.2f}")
    for tag, outcome in (
        ("HeightNight", "night height-adjusted"),
        ("HeightMean", "all height-adjusted"),
        ("HeightGap", "height_gap_m"),
    ):
        hit = h2[(h2.pair == CERRA_PAIR) & (h2.outcome == outcome) & (h2.scope == "all 134 sites")]
        if len(hit):
            r = hit.iloc[0]
            put_ci(tag + "Slope", r.slope, r.lo, r.hi, 2 if tag != "HeightGap" else 1)


def write_values():
    lines = ["% Written by figures_drivers_weather.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "drivers_weather_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote drivers_weather_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    h1, h2, s2, c2, h3, h4, summary = load()
    explain(h1, summary.get("h3", {}), h4, summary)
    fit_figure(h1, s2, h2)
    classes_figure(h3, h4)
    values(h1, h2, c2, h3, h4, summary)
    write_values()
