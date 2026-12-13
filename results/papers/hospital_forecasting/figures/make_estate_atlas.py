"""Draw the geography, meter and estates panels of Figure 1 from the study archives.

Only generalised group locations, counts, repeated-week profiles and broad descriptors
are exported. The meter and mobility panels use the same local selection rule.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import INK, configure, panel
from scipy.cluster.hierarchy import fcluster, linkage
from shapely import set_precision, to_wkt

HERE = Path(__file__).resolve().parent
PROJECT = (HERE / "../../../..").resolve()
DATA = PROJECT / "code/data"
REPORTS = PROJECT / "results/experiments"
FORECAST = REPORTS / "hospital_forecast"
START = pd.Timestamp("2024-04-01", tz="Europe/London")
END = pd.Timestamp("2025-01-01", tz="Europe/London")
LINK_METRES = 12_000
ROUND_METRES = 10_000
SINGLE_SITE_AREA = 2.8**2  # pt² at the source figure width
SOURCE = HERE.parent / "revision/estate_atlas_data.csv"
GROUPS = "Site group (rounded British National Grid centre)"
PROFILE = "Example site observed import (% of Apr–Dec 2024 mean)"
BLUE, RIBBON = "#006B9D", "#C7E4F0"
LAND, SITE = "#EEF1F1", "#007569"


def read_meters():
    roster = pd.read_csv(FORECAST / "main/roster.csv").set_index("site")
    columns = pd.read_parquet(FORECAST / "main/issues.parquet", columns=["j", "site"])
    codes = columns.drop_duplicates().set_index("j").sort_index().site
    np.testing.assert_array_equal(codes.index, np.arange(len(roster)))
    assert set(codes) == set(roster.index)
    with np.load(FORECAST / "main/panel.npz") as panel:
        local = pd.to_datetime(panel["utc"], unit="ns", utc=True).tz_convert("Europe/London")
        period = (local >= START) & (local < END)
        meters = pd.DataFrame(panel["y"][period], index=local[period], columns=codes.to_numpy())
    return roster, meters


def middle_shared_site(meters):
    linked = pd.read_csv(FORECAST / "mobility/roster.csv")
    shared = meters.columns.intersection(linked.site)
    medians = meters[shared].median().dropna().sort_index()
    return (medians - medians.median()).abs().idxmin()


def select_example_site():
    """Identify the example on the restricted archives, never in the published source table."""
    return middle_shared_site(read_meters()[1])


def typical_week(series):
    frame = pd.DataFrame({"value": series / series.mean() * 100})
    # Give each calendar date equal weight when autumn clocks repeat a local slot.
    frame = frame.groupby(frame.index.tz_localize(None)).mean()
    clock = frame.index
    frame["weekday"] = clock.weekday
    frame["half_hour"] = clock.hour * 2 + clock.minute // 30
    groups = frame.groupby(["weekday", "half_hour"]).value
    data = groups.quantile([0.25, 0.5, 0.75]).unstack()
    data.columns = ["lower_quartile", "median", "upper_quartile"]
    data["n_weeks"] = groups.count()
    assert len(data) == 336 and data.n_weeks.min() > 25
    return data.reset_index()


def locations(roster):
    geo = pd.read_parquet(DATA / "geo/sites_geo.parquet").set_index("site_code")
    points = geo.loc[roster.index, ["eastings", "northings"]].sort_values(["eastings", "northings"])
    assert points.index.is_unique and np.isfinite(points).all().all()
    # Single linkage groups sites connected by successive short geographic links.
    groups = points.groupby(fcluster(linkage(points, method="single"), LINK_METRES, "distance"))
    centres = (groups.mean() / ROUND_METRES).round().astype(int) * ROUND_METRES
    centres["site_count"] = groups.size()
    centres = centres.sort_values(["eastings", "northings"]).reset_index(drop=True)
    countries = gpd.read_file(DATA / "geo/countries_uk.geojson").to_crs(27700)
    land = countries.loc[countries.CTRY24NM.eq("England"), "geometry"].iloc[0].simplify(350)
    regions = gpd.read_file(DATA / "geo/nhs_regions_en.geojson").to_crs(27700)
    # At panel scale 100 m is less than a tenth of a pixel. Store generalised
    # public boundaries in British National Grid metres for an offline redraw.
    land = set_precision(land, 100)
    outlines = pd.DataFrame(
        {
            "label": regions.NHSER24NM,
            "wkt_bng": to_wkt(
                set_precision(regions.geometry.simplify(450).array, 100).tolist(),
                rounding_precision=0,
            ),
        }
    )
    coast = pd.DataFrame({"label": ["England"], "wkt_bng": [to_wkt(land, rounding_precision=0)]})
    return pd.concat(
        [
            centres.assign(series=GROUPS),
            outlines.assign(series="NHS England region"),
            coast.assign(series="Country outline"),
        ],
        ignore_index=True,
    )


def building_records(roster):
    from sense_energy.data.dec import latest_per_building

    stamp = pd.Timestamp("2024-12-31")
    postcodes = pd.read_parquet(DATA / "interim/dec_sites.parquet").set_index("site_code")
    postcodes = postcodes.loc[roster.index, "postcode_norm"].dropna()
    certificates = pd.read_parquet(DATA / "interim/dec_certificates.parquet")
    current = certificates[
        certificates.postcode_norm.isin(postcodes)
        & certificates.registration_date.le(stamp)
        & certificates.valid_until.ge(stamp)
    ]
    latest = latest_per_building(current, until=stamp).dropna(subset="operational_rating")
    # MHCLG, The government methodology for operational ratings, section 3.7.
    bands = pd.cut(
        latest.operational_rating,
        [-np.inf, 25, 50, 75, 100, 125, 150, np.inf],
        labels=list("ABCDEFG"),
    ).value_counts(sort=False)
    changes = pd.read_csv(REPORTS / "estates/eric_changes.csv").set_index("site_code")
    paired = changes.reindex(roster.index)[["led_pct_2324", "led_pct_2425"]].dropna()
    return bands, {
        "rated_sites": int(postcodes.isin(latest.postcode_norm).sum()),
        "matched_led_sites": len(paired),
        "led_increase": int((paired.led_pct_2425 - paired.led_pct_2324 >= 10).sum()),
    }


def draw_map(fig, records):
    ax = fig.add_axes([0.025, 0.115, 0.425, 0.80])
    land = records[records.series.eq("Country outline")]
    regions = records[records.series.eq("NHS England region")]
    sites = records.loc[records.series.eq(GROUPS)].sort_values("site_count", ascending=False)
    gpd.GeoSeries.from_wkt(land.wkt_bng, crs=27700).plot(
        ax=ax, color=LAND, edgecolor="#A2AFB2", lw=0.45
    )
    gpd.GeoSeries.from_wkt(regions.wkt_bng, crs=27700).boundary.plot(
        ax=ax, color="#A1AFB1", lw=0.32
    )
    ax.scatter(
        sites.eastings,
        sites.northings,
        s=SINGLE_SITE_AREA * sites.site_count,
        color=SITE,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    ax.set(xlim=(100_000, 665_000), ylim=(0, 672_000))
    ax.set_axis_off()
    ax.plot([120_000, 220_000], [250_000, 250_000], color=INK, lw=0.8)
    ax.text(170_000, 238_000, "100 km", ha="center", va="top")

    key = fig.add_axes([0.055, 0.003, 0.378, 0.095])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.set_axis_off()
    key.text(0.06, 0.49, "Sites", va="center")
    for x, count in zip([0.31, 0.55, 0.78], [1, 5, int(sites.site_count.max())], strict=True):
        key.scatter(x, 0.49, s=SINGLE_SITE_AREA * count, color=SITE, edgecolors="white", lw=0.35)
        key.annotate(
            str(count),
            (x, 0.49),
            xytext=(1.4 * np.sqrt(count) + 3, 0),
            textcoords="offset points",
            va="center",
        )


def draw_meter(fig, data):
    ax = fig.add_axes([0.585, 0.579, 0.393, 0.270])
    x = data.weekday + data.half_hour / 48
    ax.fill_between(x, data.lower_quartile, data.upper_quartile, color=RIBBON, lw=0)
    ax.plot(x, data["median"], color=BLUE, lw=1.05)
    ax.axhline(100, color="#888888", ls=(0, (2, 2)), lw=0.55, zorder=0)
    ax.set(xlim=(0, 7), ylabel="Import (% of mean)", yticks=[50, 100, 150])
    ax.set_xticks(np.arange(7) + 0.5, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.tick_params(pad=2)


def draw_buildings(fig, bands):
    ax = fig.add_axes([0.585, 0.155, 0.393, 0.261])
    ax.bar(bands.index, bands.to_numpy(), width=0.65, color="#83999B", lw=0)
    ax.set(
        ylabel="Cohort buildings",
        xlabel="Energy certificate band",
        yticks=[0, 10, 20],
        ylim=(0, 21),
    )
    ax.tick_params(pad=2)


def refresh_source():
    roster, meters = read_meters()
    site_id = middle_shared_site(meters)
    data = typical_week(meters[site_id])
    bands, stats = building_records(roster)
    extra = {
        **stats,
        "sites": len(roster),
        "trusts": roster.organisation_name.nunique(),
        "rated_buildings": int(bands.sum()),
    }
    site = roster.loc[site_id]
    notes = {
        "site_use": site.site_use_type,
        "gas_use": "Recorded" if site.gas_kwh > 0 else "None reported",
        "CHP": "None reported" if site.chp_units == 0 else "Recorded",
        "heat_pumps": "None reported" if site.heat_pumps == 0 else "Recorded",
    }
    records = pd.concat(
        [
            locations(roster),
            data.assign(series=PROFILE),
            bands.rename("value").rename_axis("label").reset_index().assign(series="DEC buildings"),
            pd.DataFrame(extra.items(), columns=["label", "value"]).assign(
                series="Cohort descriptors"
            ),
            pd.DataFrame(notes.items(), columns=["label", "category"]).assign(
                series="Example estate"
            ),
        ],
        ignore_index=True,
    )
    records.to_csv(SOURCE, index=False, float_format="%.4f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Rebuild the publication CSV from controlled study archives.",
    )
    if parser.parse_args().refresh_data:
        refresh_source()
    configure()
    records = pd.read_csv(SOURCE)
    stats = records[records.series.eq("Cohort descriptors")].set_index("label").value.astype(int)
    bands = records[records.series.eq("DEC buildings")].set_index("label").value.astype(int)
    assert records.loc[records.series.eq(GROUPS), "site_count"].sum() == stats.sites
    fig = plt.figure(figsize=(180 / 25.4, 76 / 25.4))
    panel(fig, 0.012, 0.94, "a", "English NHS sites")
    panel(fig, 0.495, 0.94, "b", "Day hospital electricity and cohort ratings")
    draw_map(fig, records)
    draw_meter(fig, records[records.series.eq(PROFILE)])
    draw_buildings(fig, bands)
    fig.savefig(
        HERE / "estate_atlas.pdf", metadata={"Title": "Hospital geography, meters and estates"}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
