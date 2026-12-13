"""Explain the inputs beyond the meter: overview, road traffic, site visits and nearby meters.

Writes figures/inputs_overview.pdf, traffic_explain.pdf, visits_explain.pdf and
neighbours_explain.pdf, and the slide numbers to inputs_values.tex. Every number comes
from the study archives: the 2024 visit study (31 sites), the WebTRIS counter join, the
visit counts and the main-study meter panel. No site, trust or road is named.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures_mobility import ATTRIBUTION
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for folder in (
    "code/scripts/deck",
    "code/scripts/hospital_forecast",
    "code/scripts/research_scope",
):
    sys.path.insert(0, str(ROOT / folder))
import _deck as style  # noqa: E402

STUDY = ROOT / "results/experiments/hospital_forecast"
REVISION = ROOT / "results/papers/hospital_forecasting/revision"
TZ = "Europe/London"
# The 2024 visit study: training, validation and test target dates (design.DATES["mobility"]).
WINDOWS = [
    ("Training", "2024-04-01", "2024-09-29"),
    ("Validation", "2024-10-01", "2024-10-30"),
    ("Test", "2024-11-01", "2024-12-31"),
]
WIDTH, HEIGHT = 145.6, 52.6
KM_PER_DEGREE = 111.195
VALUES = {}


def canvas():
    style.setup()
    return plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))


def heading(fig, x, text):
    fig.text(x, 0.975, text, fontsize=6.7, weight="bold", va="top")


def save(fig, name, title, attribution=False):
    metadata = {"Title": title, "CreationDate": None}
    if attribution:
        metadata["Subject"] = ATTRIBUTION
    fig.savefig(HERE / "figures" / f"{name}.pdf", metadata=metadata)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def ordinary_days(index):
    """2024 days without English bank holidays and the Christmas and New Year break."""
    from sense_energy.experiments.features import _holiday_set

    holidays = pd.DatetimeIndex(sorted(_holiday_set([2024])))
    christmas = (index.month == 12) & (index.day >= 24)
    new_year = (index.month == 1) & (index.day <= 2)
    return ~index.isin(holidays) & ~christmas & ~new_year


def windows_bar(ax, y0, height):
    """Training, validation and test dates of the 2024 study as a thin bar above a time axis."""
    colors = {"Training": style.STONE, "Validation": style.MID_GREY, "Test": style.LIGHT_BLUE}
    for label, start, end in WINDOWS:
        a, b = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
        ax.add_patch(
            Rectangle(
                (a, y0),
                b - a,
                height,
                transform=ax.get_xaxis_transform(),
                color=colors[label],
                lw=0,
                clip_on=False,
            )
        )
        lift = 0.085 if label == "Validation" else 0.0
        ax.text(
            a + (b - a) / 2,
            y0 + height + 0.015 + lift,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=style.CHARCOAL,
        )
    ax.axvspan(
        pd.Timestamp("2024-11-01"),
        pd.Timestamp("2025-01-01"),
        color=style.LIGHT_BLUE,
        alpha=0.18,
        lw=0,
        zorder=0,
    )


def month_axis(ax):
    ticks = pd.date_range("2024-01-01", "2024-12-01", freq="2MS")
    ax.set_xticks(ticks, [t.strftime("%b") for t in ticks])
    ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))


# --------------------------------------------------------------------------------------- data


def mobility_roster():
    roster = pd.read_csv(STUDY / "mobility/roster.csv")
    assert len(roster) == 31 and roster.organisation_name.nunique() == 15
    return roster


def visit_counts(roster):
    from updated_mobility import source

    counts, _, _, matched = source()
    assert roster.site.isin(matched.index).all()
    visits = counts[matched.reindex(roster.site).to_numpy()].set_axis(roster.site, axis=1)
    VALUES["InpVisitOutlines"] = f"{counts.shape[1]:,}"
    VALUES["InpVisitMatched"] = str(len(matched))
    return visits


def road_counters(roster):
    from traffic_webtris import JOIN, MAX_KM, public_daily

    assert MAX_KM == 5
    link = (
        pd.read_parquet(JOIN, columns=["site_code", "detector_id", "distance_km"])
        .dropna()
        .drop_duplicates()
    )
    link = link.loc[link.site_code.isin(roster.site)].set_index("site_code")
    assert link.index.is_unique and link.detector_id.is_unique
    catalog = pd.DataFrame(
        json.loads((ROOT / "code/data/external/dft/webtris/sites.json").read_bytes())["sites"]
    )
    catalog = catalog.assign(Id=catalog.Id.astype(str)).set_index("Id")
    link["lat"] = catalog.Latitude.reindex(link.detector_id.astype(str)).to_numpy()
    link["lon"] = catalog.Longitude.reindex(link.detector_id.astype(str)).to_numpy()
    flows = {d: public_daily(str(d)).set_index("day") for d in link.detector_id}
    complete = {
        d: f.loc["2024-01-01":"2024-12-31", "vehicles"].notna().sum() for d, f in flows.items()
    }
    link["complete_2024"] = link.detector_id.map(complete)
    VALUES["InpTrafficSites"] = str(len(link))
    VALUES["InpTrafficKm"] = f"{link.distance_km.median():.1f}"
    return link, flows


def site_geography():
    from sense_energy.config import DATA_DIR

    return pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")


def neighbour_example():
    """Main-study example: the site whose eight nearest sites are at the median mean distance,
    on the test issue with the largest weighted 24-hour change at those sites."""
    from design import load
    from engineered_spatial import kriged, origin_fields
    from spatial import geography

    out, keys, arrays = load("main")
    distance, geo = geography(out)
    support = pd.read_csv(out / "engineering/spatial_support.csv").query(
        "model == 'gp_matched_shrink'"
    )
    day_ahead = support.query("lead == 1").iloc[0]
    count, radius = int(day_ahead.neighbors), float(day_ahead.range_km)
    assert (count, radius) == (8, 60.0)
    longer = support.query("lead == 14").iloc[0]
    VALUES["InpGpSites"] = str(count)
    VALUES["InpGpRange"] = f"{radius:.0f}"
    VALUES["InpGpSitesLong"] = f"{int(longer.neighbors)}"
    VALUES["InpGpRangeLong"] = f"{longer.range_km:.0f}"
    VALUES["InpGpDonorKm"] = f"{day_ahead.mean_donor_distance_km:.0f}"

    nearest = np.sort(distance, axis=1)[:, 1 : count + 1].mean(axis=1)
    target = int(np.argmin(np.abs(nearest - np.median(nearest))))
    y = arrays["y"]
    test = keys.loc[keys.split.eq("test")]
    best = None
    for last in np.sort(test["last"].unique()):
        _, _, anomaly = origin_fields(y, int(last))
        if not np.isfinite(anomaly[target]).all():
            continue
        estimate, _ = kriged(anomaly[None], distance, count, radius)
        if best is None or abs(estimate[0, target, 1]) > abs(best[1]):
            best = (int(last), estimate[0, target, 1])
    last = best[0]
    _, _, anomaly = origin_fields(y, last)
    available = np.isfinite(anomaly).all(axis=1)
    u = np.sqrt(3) * distance / radius
    kernel = (1 + u) * np.exp(-u)
    covariance = kernel + 0.35 * np.eye(len(distance))
    allowed = available.copy()
    allowed[target] = False
    donors = np.argsort(-np.where(allowed, kernel[target], -np.inf), kind="stable")[:count]
    weights = np.linalg.solve(covariance[np.ix_(donors, donors)], kernel[target, donors])
    estimate, _ = kriged(anomaly[None], distance, count, radius)
    np.testing.assert_allclose(weights @ anomaly[donors], estimate[0, target], rtol=1e-9)

    # Half-hourly change from the usual weekly pattern over the 24 hours before the issue.
    window = np.arange(last - 47, last + 1)
    span = np.arange(last - 335, last + 1)
    prior = y[span[None, :] - np.arange(1, 5)[:, None] * 336]
    with np.errstate(invalid="ignore"):
        scale = np.maximum(np.nanmean(prior, axis=(0, 1)), 0.1)
        usual = np.nanmean(y[window[None, :] - np.arange(1, 5)[:, None] * 336], axis=0)
    change = np.clip((y[window] - usual) / scale, -3, 3)
    stamps = pd.to_datetime(arrays["utc"][window], unit="ns", utc=True).tz_convert(TZ)
    issue = stamps[-1] + pd.Timedelta(minutes=30)

    lat = np.radians(geo.latitude.to_numpy())
    east = (
        KM_PER_DEGREE
        * np.cos(lat[target])
        * (geo.longitude.to_numpy() - geo.longitude.iloc[target])
    )
    north = KM_PER_DEGREE * (geo.latitude.to_numpy() - geo.latitude.iloc[target])
    VALUES["InpNeighbourKm"] = f"{nearest[target]:.0f}"
    VALUES["InpExampleSites"] = f"{change[:, donors].shape[1]}"
    VALUES["InpExampleNear"] = f"{100 * estimate[0, target, 1]:.0f}"
    VALUES["InpExampleOwn"] = f"{100 * anomaly[target, 1]:.0f}"
    return dict(
        target=target,
        donors=donors,
        weights=weights,
        distance=distance[target],
        east=east,
        north=north,
        change=change,
        stamps=stamps,
        issue=issue,
        weighted=change[:, donors] @ weights,
        radius=radius,
        lat=geo.latitude.iloc[target],
        lon=geo.longitude.iloc[target],
    )


# ------------------------------------------------------------------------------- 1. overview

KIND = {
    "known": (style.TEXT_TEAL, "o"),
    "forecast": (style.BLUE, "o"),
    "past": (style.TEXT_ORANGE, "o"),
    "fixed": (style.ASH, "o"),
}


def dec_counts():
    from forecast_site_groups import CUTOFF, site_band_codes

    from sense_energy.config import DATA_DIR

    roster = pd.read_csv(STUDY / "main/roster.csv")
    postcodes = (
        pd.read_parquet(DATA_DIR / "interim/dec_sites.parquet")
        .set_index("site_code")
        .postcode_norm.reindex(pd.Index(roster.site, name="site"))
    )
    certs = pd.read_parquet(DATA_DIR / "interim/dec_certificates.parquet")
    bands = site_band_codes(certs, postcodes, CUTOFF)
    counts = bands.map(lambda b: b if b in ("Mixed", "No match") else "one").value_counts()
    assert (counts["one"], counts["Mixed"], counts["No match"]) == (38, 8, 31)
    VALUES["InpDecOneBand"] = str(counts["one"])
    VALUES["InpDecMixed"] = str(counts["Mixed"])
    VALUES["InpDecNone"] = str(counts["No match"])
    return counts["one"]


def overview(example):
    ladder = pd.read_csv(STUDY / "mobility/input_ladder/scores.csv")
    common = ladder.query("sample == 'all_inputs_observed'")
    assert common.sites.eq(16).all() and common.rows.eq(38506).all()
    VALUES["InpCommonSites"] = "16"
    VALUES["InpCommonReadings"] = "38,506"
    rated = dec_counts()
    rows = [
        (
            "Calendar",
            "Weekday, time, holidays",
            "Same for all sites",
            "Half-hour",
            "known",
            "Known in advance",
            "77",
            "31",
        ),
        (
            "Weather forecast",
            "ECMWF control forecast",
            "Nearest point of\na 0.5° grid",
            "6 hours, set to\nhalf-hours",
            "forecast",
            "Forecast for 1 and\n2 days ahead",
            "77",
            "31",
        ),
        (
            "Road traffic",
            "National Highways",
            "One road counter\nwithin 5 km",
            "Day",
            "past",
            "Same weekday,\n10–17 weeks before",
            "–",
            VALUES["InpTrafficSites"],
        ),
        (
            "Site visits",
            "Mobile-phone data",
            "Site outline",
            "Day",
            "past",
            "Past days only;\nrelease time unknown",
            "–",
            "31",
        ),
        (
            "Nearby meter readings",
            "Meters at other sites",
            "8 nearest sites\n(12 at 7 and 14 days)",
            "Half-hour",
            "past",
            "Readings up to\nthe issue",
            "77",
            "–",
        ),
        (
            "Energy rating",
            "Display Energy Certificates",
            "Buildings at the\nsite postcode",
            "Year",
            "fixed",
            "Fixed between\nrenewals",
            str(rated),
            "–",
        ),
    ]
    fig = canvas()
    table = fig.add_axes([0.0, 0.0, 0.722, 1.0])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.axis("off")
    columns = [
        (0.006, "Input", "left"),
        (0.268, "Spatial unit", "left"),
        (0.478, "Time step", "left"),
        (0.632, "At the 16:30 issue", "left"),
        (0.905, "Main\nstudy", "center"),
        (0.972, "2024\nstudy", "center"),
    ]
    for x, label, align in columns:
        table.text(
            x,
            0.925,
            label,
            ha=align,
            va="center",
            fontsize=6.3,
            color=style.BLUE,
            weight="bold",
            linespacing=1.05,
        )
    table.plot([0.006, 1.0], [0.85, 0.85], color=style.ASH, lw=0.6)
    step = 0.135
    for i, (name, source, spatial, time, kind, issue, main, cohort) in enumerate(rows):
        y = 0.775 - i * step
        if i:
            table.plot([0.006, 1.0], [y + step / 2] * 2, color=style.STONE, lw=0.4)
        table.text(0.006, y + 0.024, name, fontsize=6.5, weight="bold", va="center")
        table.text(0.006, y - 0.032, source, fontsize=5.7, color=style.ASH, va="center")
        for x, text in ((0.268, spatial), (0.478, time)):
            table.text(x, y, text, fontsize=6.1, va="center", linespacing=1.1)
        color, marker = KIND[kind]
        table.plot(0.640, y, marker=marker, ms=3.2, color=color, clip_on=False)
        table.text(0.657, y, issue, fontsize=6.1, va="center", linespacing=1.1)
        for x, value in ((0.905, main), (0.972, cohort)):
            table.text(
                x,
                y,
                value,
                fontsize=6.5,
                ha="center",
                va="center",
                color=style.CHARCOAL if value != "–" else style.MID_GREY,
            )

    # Spatial scales around the example site of the nearby-meter slide (km, to scale).
    heading(fig, 0.741, "Scales around one site")
    ax = fig.add_axes([0.737, 0.02, 0.261, 0.87])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set(xlim=(-42, 51), ylim=(-44, 44))
    # One forecast value covers a 0.5 degree cell; drawn around the site to show its size.
    cos = np.cos(np.radians(example["lat"]))
    cw, ch = KM_PER_DEGREE * cos * 0.5, KM_PER_DEGREE * 0.5
    VALUES["InpCellEW"] = f"{cw:.0f}"
    VALUES["InpCellNS"] = f"{ch:.0f}"
    ax.add_patch(
        Rectangle(
            (-cw / 2, -ch / 2),
            cw,
            ch,
            facecolor=style.SHELL,
            edgecolor=style.BLUE,
            lw=0.7,
            ls=(0, (3, 1.5)),
            zorder=0,
        )
    )
    for j in example["donors"]:
        ax.plot(
            [0, example["east"][j]], [0, example["north"][j]], color=style.STONE, lw=0.5, zorder=1
        )
        ax.plot(
            example["east"][j], example["north"][j], "o", ms=2.6, color=style.TEXT_TEAL, zorder=3
        )
    ax.add_patch(
        Circle(
            (0, 0),
            5,
            facecolor="white",
            edgecolor=style.TEXT_ORANGE,
            lw=0.7,
            ls=(0, (1.5, 1)),
            zorder=2,
        )
    )
    ax.plot(0, 0, "o", ms=3.0, color=style.CHARCOAL, zorder=4)
    ax.plot([5.4, 18.0], [0, 0], color=style.TEXT_ORANGE, lw=0.5, zorder=2)
    labels = [
        (
            -cw / 2,
            -ch / 2 - 1.5,
            f"Weather: one grid cell,\n{cw:.0f} × {ch:.0f} km",
            style.BLUE,
            "left",
            "top",
        ),
        (-41.5, 43.5, "Nearby meters:\n8 nearest sites", style.TEXT_TEAL, "left", "top"),
        (18.8, 0, "Road counter\nwithin 5 km", style.TEXT_ORANGE, "left", "center"),
        (-6.2, 0, "Site", style.CHARCOAL, "right", "center"),
    ]
    for x, y, text, color, ha, va in labels:
        ax.text(x, y, text, color=color, fontsize=5.6, ha=ha, va=va, linespacing=1.05, zorder=5)
    ax.plot([30.0, 50.0], [41] * 2, color=style.CHARCOAL, lw=0.8)
    ax.text(40.0, 39.5, "20 km", fontsize=5.6, ha="center", va="top")
    save(
        fig,
        "inputs_overview",
        "Forecast inputs and their spatial and temporal scales",
        attribution=True,
    )


# -------------------------------------------------------------------------------- 2. traffic


def traffic(roster, link, flows):
    geo = site_geography().loc[roster.site]
    example = link.sort_values(["complete_2024", "distance_km"], ascending=[False, True]).iloc[0]
    flow = flows[example.detector_id].loc["2024-01-01":"2024-12-31"]
    VALUES["InpTrafficExampleDays"] = str(int(flow.vehicles.notna().sum()))
    VALUES["InpTrafficExampleKm"] = f"{example.distance_km:.1f}"
    # Lead-one input for target day D: the median of D-7's own 9-16 week window = weeks 10-17.
    full = flows[example.detector_id]
    target_days = pd.date_range("2024-01-01", "2024-12-31")
    feature = full.historical_vehicles.reindex(target_days - pd.Timedelta(days=7)).to_numpy()

    fig = canvas()
    heading(fig, 0.008, "Sites and road counters")
    heading(fig, 0.272, "Daily vehicles at one counter, 2024")
    heading(fig, 0.735, "Input for one target day")

    m = fig.add_axes([0.0, 0.215, 0.235, 0.68])
    style.england_map(m)
    linked = geo.index.isin(link.index)
    m.scatter(
        geo.longitude[linked],
        geo.latitude[linked],
        s=7,
        color=style.BLUE,
        lw=0,
        zorder=4,
        label=f"Site with a counter ({linked.sum()})",
    )
    m.scatter(
        geo.longitude[~linked],
        geo.latitude[~linked],
        s=7,
        facecolor="white",
        edgecolor=style.ASH,
        lw=0.5,
        zorder=3,
        label=f"Site without a counter ({(~linked).sum()})",
    )
    m.scatter(
        link.lon,
        link.lat,
        s=9,
        marker="^",
        color=style.TEXT_ORANGE,
        lw=0,
        zorder=3,
        label="Road counter",
    )
    m.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, -0.01),
        fontsize=5.7,
        handletextpad=0.2,
        borderaxespad=0,
        labelspacing=0.2,
        handlelength=0.9,
    )

    ax = fig.add_axes([0.318, 0.265, 0.385, 0.53])
    weekend = flow.index.dayofweek >= 5
    k = flow.vehicles / 1000
    ax.plot(flow.index[~weekend], k[~weekend], "o", ms=1.0, color=style.BLUE, label="Weekday count")
    ax.plot(
        flow.index[weekend], k[weekend], "o", ms=1.0, color=style.LIGHT_BLUE, label="Weekend count"
    )
    ax.plot(
        target_days,
        feature / 1000,
        "o",
        ms=0.7,
        color=style.TEXT_ORANGE,
        label="Input for that day",
    )
    month_axis(ax)
    ax.set(ylim=(0, np.nanmax(k) * 1.08), ylabel="Vehicles each day (thousands)")
    ax.grid(axis="y")
    windows_bar(ax, 1.04, 0.035)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.47, -0.13),
        ncol=3,
        fontsize=5.8,
        handlelength=0.8,
        columnspacing=0.9,
        markerscale=2.8,
        handletextpad=0.3,
    )

    # Schematic: weeks before the target day, the eight same weekdays and their median.
    s = fig.add_axes([0.735, 0.08, 0.26, 0.80])
    s.set(xlim=(-19.2, 1.4), ylim=(-1.15, 1.6))
    s.axis("off")
    s.plot([-18.5, 0.6], [0, 0], color=style.ASH, lw=0.6)
    for week in range(0, 19, 2):
        s.plot([-week, -week], [-0.06, 0.06], color=style.ASH, lw=0.5)
        s.text(-week, -0.17, f"{week}", ha="center", va="top", fontsize=5.6)
    s.text(-9, -0.55, "Weeks before the target day", ha="center", va="top", fontsize=5.8)
    for week in range(10, 18):
        s.add_patch(Rectangle((-week - 0.32, 0.12), 0.64, 0.36, color=style.TEXT_ORANGE, lw=0))
    s.add_patch(Rectangle((-0.32, 0.12), 0.64, 0.36, color=style.CHARCOAL, lw=0))
    s.text(0, 0.62, "Target\nday", ha="center", va="bottom", fontsize=5.6, linespacing=1.05)
    s.text(
        -13.5,
        0.62,
        "8 same weekdays",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=style.TEXT_ORANGE,
    )
    s.add_patch(
        FancyArrowPatch(
            (-13.5, 1.0),
            (-1.2, 1.0),
            arrowstyle="-|>",
            mutation_scale=5,
            color=style.CHARCOAL,
            lw=0.6,
            connectionstyle="arc3,rad=-0.25",
        )
    )
    s.text(-7.0, 1.42, "Median of complete days", ha="center", va="bottom", fontsize=5.8)
    save(fig, "traffic_explain", "Road traffic counts and how they enter the forecast")


# --------------------------------------------------------------------------------- 3. visits


def visits(roster, counts):
    ordinary = ordinary_days(counts.index)
    medians = counts[ordinary].median()
    example = (medians - medians.median()).abs().sort_values(kind="stable").index[0]
    series = 100 * counts[example] / medians[example]
    profile = counts[ordinary].groupby(counts.index[ordinary].dayofweek).median() / medians * 100
    VALUES["InpVisitMedianDaily"] = f"{medians.median():.0f}"
    VALUES["InpVisitWeekend"] = f"{profile.loc[[5, 6]].mean().median():.0f}"
    VALUES["InpVisitWeekday"] = f"{profile.loc[[0, 1, 2, 3, 4]].mean().median():.0f}"

    fig = canvas()
    heading(fig, 0.008, "Daily visits at one site, 2024")
    heading(fig, 0.452, "Visits by weekday, 31 sites")
    heading(fig, 0.712, "How the forecasts used visits")

    ax = fig.add_axes([0.068, 0.265, 0.33, 0.53])
    weekend_day = series.index.dayofweek >= 5
    ax.plot(
        series.index[~weekend_day],
        series[~weekend_day],
        "o",
        ms=1.0,
        color=style.BLUE,
        label="Weekday",
    )
    ax.plot(
        series.index[weekend_day],
        series[weekend_day],
        "o",
        ms=1.0,
        color=style.LIGHT_BLUE,
        label="Weekend",
    )
    ax.axhline(100, color=style.ASH, lw=0.5, ls=(0, (2, 2)))
    month_axis(ax)
    ax.set(ylim=(0, max(170, series.max() * 1.06)), ylabel="Visits (% of site median)")
    ax.grid(axis="y")
    windows_bar(ax, 1.04, 0.035)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=5.8,
        markerscale=2.5,
        handlelength=0.8,
    )

    p = fig.add_axes([0.478, 0.265, 0.19, 0.53])
    x = np.arange(7)
    for site in profile:
        p.plot(x, profile[site], color=style.STONE, lw=0.45, zorder=1)
    band = p.fill_between(
        x,
        profile.quantile(0.25, axis=1),
        profile.quantile(0.75, axis=1),
        color=style.LIGHT_BLUE,
        alpha=0.5,
        lw=0,
        zorder=2,
    )
    (line,) = p.plot(
        x, profile.median(axis=1), color=style.BLUE, lw=1.1, marker="o", ms=2.2, zorder=3
    )
    p.set(
        xlim=(-0.3, 6.3),
        ylim=(0, 175),
        xticks=x,
        yticks=[0, 50, 100, 150],
        xticklabels=["M", "T", "W", "T", "F", "S", "S"],
        ylabel="Visits (% of median)",
    )
    p.grid(axis="y")
    (site_line,) = p.plot([], [], color=style.STONE, lw=0.8)
    p.legend(
        [line, band, site_line],
        ["Median", "Middle 50%", "One site"],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.13),
        ncol=3,
        fontsize=5.7,
        handlelength=0.9,
        columnspacing=0.6,
        handletextpad=0.3,
    )

    # Schematic: tree inputs for a forecast issued at 16:30 the day before, then the
    # weekend-profile forecast from eight past weeks.
    s = fig.add_axes([0.712, 0.03, 0.283, 0.85])
    s.set(xlim=(-7.75, 0.75), ylim=(-3.35, 1.75))
    s.axis("off")
    s.text(
        -7.7,
        1.72,
        "1. Tree-based model inputs, one day ahead",
        fontsize=5.9,
        va="top",
        color=style.CHARCOAL,
        weight="bold",
    )
    s.plot([-7.6, 0.6], [0, 0], color=style.ASH, lw=0.6)
    for d in range(-7, 1):
        s.plot([d + 0.5, d + 0.5], [-0.05, 0.05], color=style.ASH, lw=0.5)
        s.text(
            d,
            -0.1,
            "D" if d == 0 else f"D{d}".replace("-", "−"),
            ha="center",
            va="top",
            fontsize=5.4,
        )
    s.add_patch(Rectangle((-0.42, 0.08), 0.84, 0.34, color=style.CHARCOAL, lw=0))
    s.text(0, 0.50, "Target", ha="center", va="bottom", fontsize=5.5)
    for d, label in ((-2, "Last full\nday"), (-7, "Same weekday,\na week before")):
        s.add_patch(Rectangle((d - 0.38, 0.08), 0.76, 0.34, color=style.BLUE, lw=0))
        s.text(
            d,
            0.50,
            label,
            ha="center",
            va="bottom",
            fontsize=5.5,
            linespacing=1.0,
            color=style.BLUE,
        )
    issue = -1.5 + 33 / 48
    s.plot([issue, issue], [-0.02, 1.02], color=style.TEXT_ORANGE, lw=0.7, ls=(0, (2, 1.5)))
    s.text(
        issue, 1.06, "Issue 16:30", ha="center", va="bottom", fontsize=5.5, color=style.TEXT_ORANGE
    )

    s.text(
        -7.7,
        -0.85,
        "2. Weekend profile, eight weeks ahead",
        fontsize=5.9,
        va="top",
        color=style.CHARCOAL,
        weight="bold",
    )
    s.add_patch(Rectangle((-7.6, -2.05), 3.6, 0.42, color=style.BLUE, lw=0))
    s.add_patch(Rectangle((-3.4, -2.05), 3.6, 0.42, color=style.CHARCOAL, lw=0))
    s.text(
        -5.8,
        -2.15,
        "Past 8 weeks of\nvisits and meters",
        ha="center",
        va="top",
        fontsize=5.5,
        color=style.BLUE,
        linespacing=1.0,
    )
    s.text(
        -1.6,
        -2.15,
        "Next 8 weeks:\nweekend ÷ weekday\ndaytime import",
        ha="center",
        va="top",
        fontsize=5.5,
        linespacing=1.0,
    )
    s.text(-5.8, -1.55, "to 27 Oct 2024", ha="center", va="bottom", fontsize=5.3, color=style.ASH)
    s.text(-1.6, -1.55, "4 Nov to 29 Dec", ha="center", va="bottom", fontsize=5.3, color=style.ASH)
    s.add_patch(
        FancyArrowPatch(
            (-4.25, -1.84),
            (-3.55, -1.84),
            arrowstyle="-|>",
            mutation_scale=4.5,
            color=style.CHARCOAL,
            lw=0.6,
        )
    )
    save(
        fig, "visits_explain", "Site visit counts and how they enter the forecast", attribution=True
    )


# ----------------------------------------------------------------------------- 4. neighbours


def neighbours(example):
    summary = (
        pd.read_csv(REVISION / "spatial_summary.csv")
        .query("lead == 1 and conditioning == 'clock and elapsed lead'")
        .set_index("metric")
    )
    upper = summary.loc["upper_pct"]
    assert upper.matched_triples == 302 and upper.focal_sites == 77
    VALUES["InpTriples"] = str(int(upper.matched_triples))
    VALUES["InpPeerPct"] = f"{upper.peer:.1f}"
    VALUES["InpControlPct"] = f"{upper.control:.1f}"
    VALUES["InpTripleKm"] = f"{upper.median_peer_distance_km:.0f}"
    VALUES["InpExampleWeightSum"] = f"{example['weights'].sum():.2f}"

    target, donors, weights = example["target"], example["donors"], example["weights"]
    east, north = example["east"], example["north"]
    fig = canvas()
    heading(fig, 0.008, "8 nearest sites")
    heading(fig, 0.232, "Change from the usual week")
    heading(fig, 0.537, "Weight by distance")
    heading(fig, 0.785, "Three-site comparison")

    m = fig.add_axes([0.0, 0.10, 0.205, 0.78])
    m.set_aspect("equal")
    m.axis("off")
    reach = 41
    m.set(xlim=(-reach, reach), ylim=(-reach, reach))
    for r in (10, 20, 30, 40):
        m.add_patch(Circle((0, 0), r, fill=False, edgecolor=style.STONE, lw=0.45))
    for r in (20, 40):
        m.text(0, -r - 0.8, f"{r} km", fontsize=5.2, color=style.ASH, ha="center", va="top")
    near = np.hypot(east, north) < 39
    others = np.setdiff1d(np.flatnonzero(near), [target, *donors])
    m.plot(east[others], north[others], "o", ms=2.0, mfc="white", mec=style.MID_GREY, mew=0.5)
    for j, w in zip(donors, weights, strict=True):
        m.plot([0, east[j]], [0, north[j]], color=style.STONE, lw=0.5, zorder=1)
        m.plot(
            east[j],
            north[j],
            "o",
            ms=1.8 + 3.2 * max(w, 0) / weights.max(),
            color=style.TEXT_TEAL,
            zorder=3,
        )
    m.plot(0, 0, "o", ms=3.4, color=style.CHARCOAL, zorder=4)
    m.text(
        -2.8,
        0,
        "Site",
        ha="right",
        va="center",
        fontsize=5.6,
        zorder=5,
        bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"),
    )

    ax = fig.add_axes([0.282, 0.345, 0.225, 0.45])
    hours = np.arange(-len(example["stamps"]) + 1, 1) / 2
    for j, w in zip(donors, weights, strict=True):
        ax.plot(
            hours,
            100 * example["change"][:, j],
            color=style.TEXT_TEAL,
            lw=0.5,
            alpha=0.35 + 0.65 * max(w, 0) / weights.max(),
        )
    ax.plot(hours, 100 * example["weighted"], color=style.BLUE, lw=1.3, label="Weighted mean")
    ax.plot(
        hours,
        100 * example["change"][:, target],
        color=style.CHARCOAL,
        lw=0.9,
        ls=(0, (2.5, 1.2)),
        label="The site itself",
    )
    ax.plot([], [], color=style.TEXT_TEAL, lw=0.8, label="One nearby site")
    ax.axhline(0, color=style.ASH, lw=0.5)
    ax.set(
        xlim=(-24, 0),
        xticks=[-24, -18, -12, -6, 0],
        xlabel="Hours before the issue",
        ylabel="Change (% of mean)",
    )
    ax.grid(axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.40, -0.34),
        ncol=2,
        fontsize=5.6,
        handlelength=1.2,
        columnspacing=0.6,
        labelspacing=0.2,
    )

    k = fig.add_axes([0.585, 0.345, 0.17, 0.45])
    d = np.linspace(0, 100, 201)
    u = np.sqrt(3) * d / example["radius"]
    k.plot(d, (1 + u) * np.exp(-u), color=style.ASH, lw=0.9, label="Correlation assumed")
    k.plot(
        example["distance"][donors],
        weights,
        "o",
        ms=2.6,
        color=style.TEXT_TEAL,
        label=f"Weight of a site (sum {VALUES['InpExampleWeightSum']})",
    )
    k.axhline(0, color=style.ASH, lw=0.4)
    k.set(
        xlim=(0, 100),
        ylim=(-0.05, 1.02),
        xticks=[0, 30, 60, 90],
        xlabel="Distance (km)",
        yticks=[0, 0.5, 1.0],
    )
    k.grid(axis="y")
    k.legend(
        loc="upper center",
        bbox_to_anchor=(0.36, -0.34),
        ncol=1,
        fontsize=5.6,
        handlelength=1.2,
        labelspacing=0.2,
    )

    t = fig.add_axes([0.785, 0.04, 0.21, 0.85])
    t.set(xlim=(0, 1), ylim=(0, 1))
    t.axis("off")
    focal, peer, control = (0.13, 0.60), (0.80, 0.80), (0.80, 0.36)
    for point in (peer, control):
        t.plot([focal[0], point[0]], [focal[1], point[1]], color=style.STONE, lw=0.7, zorder=1)
    km = f"{VALUES['InpTripleKm']} km"
    t.text(0.47, 0.745, km, fontsize=5.4, color=style.ASH, ha="center", rotation=13)
    t.text(0.47, 0.40, km, fontsize=5.4, color=style.ASH, ha="center", rotation=-21)
    t.plot(*focal, "o", ms=3.4, color=style.CHARCOAL, zorder=3)
    t.plot(*peer, "o", ms=3.4, color=style.BLUE, zorder=3)
    t.plot(*control, "o", ms=3.4, color=style.MID_GREY, zorder=3)
    t.text(focal[0], focal[1] - 0.07, "Site", ha="center", va="top", fontsize=5.6)
    t.text(
        peer[0] + 0.06,
        peer[1] + 0.05,
        "Similar past\nload changes",
        ha="right",
        va="bottom",
        fontsize=5.6,
        color=style.BLUE,
        linespacing=1.05,
    )
    t.text(
        control[0] + 0.06,
        control[1] - 0.06,
        "Same distance,\ntrust link and\nbed status",
        ha="right",
        va="top",
        fontsize=5.6,
        color=style.ASH,
        linespacing=1.05,
    )
    t.text(0.0, 0.03, f"{VALUES['InpTriples']} sets of three sites", fontsize=5.8, va="bottom")
    save(fig, "neighbours_explain", "Nearby meter readings as a forecast input")


def write_values():
    lines = [
        "% Written by figures_explain_inputs.py from the study archives.",
        *(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in VALUES.items()),
    ]
    (HERE / "inputs_values.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    roster = mobility_roster()
    link, flows = road_counters(roster)
    counts = visit_counts(roster)
    example = neighbour_example()
    overview(example)
    traffic(roster, link, flows)
    visits(roster, counts)
    neighbours(example)
    write_values()


if __name__ == "__main__":
    main()
