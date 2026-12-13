"""Regional variation and neighborhood similarity in the 2024 NHS visits panel."""

from zipfile import ZipFile

import geopandas as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances
from updated_mobility import DATA_DIR, OUT, ZIP, source, table


def main():
    v, _, _, matched = source()
    with ZipFile(ZIP) as z:
        ids = table(z, "ec_nhs_ids")
        travel = table(z, "ec_nhs_travel_distance").set_index("fid")
    polygons = (
        gp.read_file("zip://" + str(ZIP) + "!nhs_polygons_2026_04_04.gpkg")
        .merge(ids, left_on="MERGED_POLY_ID", right_on="merged_poly_id", validate="1:1")
        .set_index("fid")
        .reindex(v.columns)
    )
    points = (
        polygons.geometry.to_crs(27700).representative_point().to_crs(4326).to_frame("geometry")
    )
    countries = gp.read_file(DATA_DIR / "geo/countries_uk.shp").to_crs(4326)
    regions = gp.read_file(DATA_DIR / "geo/nhs_regions_en.shp").to_crs(4326)

    def labels(frame, col):
        j = gp.sjoin(points, frame[["geometry", col]], how="left", predicate="within")
        assert j.index.is_unique
        return j[col]

    region = labels(regions, "NHSER24NM").fillna(labels(countries, "CTRY24NM")).fillna("Unassigned")
    stable = v.loc[:, v.count() >= 330]
    full = v.loc[:, v.count() == 366]

    def weekend(x):
        return x.loc[x.index.dayofweek >= 5].mean() / x.loc[x.index.dayofweek < 5].mean()

    panel = pd.DataFrame(
        dict(
            region=region,
            visits=v.sum(),
            days=v.count(),
            meter=v.columns.isin(matched),
            weekend=weekend(stable),
            weekend_complete=weekend(full),
            daily=stable.median(),
            near=travel[["n250", "n500", "n1000", "n2500"]].sum(axis=1, min_count=4),
        )
    )
    summary = panel.groupby("region").agg(
        venues=("days", "size"),
        stable=("weekend", "count"),
        meter_matches=("meter", "sum"),
        recorded_visits=("visits", "sum"),
        median_daily=("daily", "median"),
        weekend_ratio=("weekend", "median"),
        complete_only_ratio=("weekend_complete", "median"),
        median_near_pct=("near", "median"),
    )
    assert summary.venues.sum() == 625 and summary.stable.sum() == 593
    summary.to_csv(OUT / "spatial_regions.csv")
    pt = points.loc[stable.columns].geometry
    dist = 6371 * haversine_distances(np.radians(np.column_stack([pt.y, pt.x])))
    np.fill_diagonal(dist, np.inf)
    rng = np.random.default_rng(20261127)
    rows = []
    for name, vals in dict(
        weekend_ratio=weekend(stable),
        log_daily=np.log(stable.median()),
        short_distance_share=panel.loc[stable.columns, "near"],
    ).items():
        a = vals.to_numpy()
        assert np.isfinite(a).all()
        for adjust in [False, True]:
            x = (
                a
                - panel.loc[stable.columns]
                .assign(value=a)
                .groupby("region")
                .value.transform("mean")
                .to_numpy()
                if adjust
                else a - a.mean()
            )
            for k in [4, 8, 16]:
                neighbors = dist.argsort(axis=1)[:, :k]

                def moran(z, neighbors=neighbors):
                    return (z * z[neighbors].mean(axis=1)).sum() / (z * z).sum()

                obs = moran(x)
                null = []
                groups = (
                    list(panel.loc[stable.columns].groupby("region").indices.values())
                    if adjust
                    else [np.arange(len(x))]
                )
                for _ in range(999):
                    z = x.copy()
                    for g in groups:
                        z[g] = rng.permutation(x[g])
                    null.append(moran(z))
                rows.append(
                    dict(
                        metric=name,
                        within_region=adjust,
                        neighbors=k,
                        moran_i=obs,
                        one_sided_p=(1 + sum(np.asarray(null) >= obs)) / 1000,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "spatial_neighbors.csv", index=False)
    # Remove each venue's calendar-month/weekday median, then the national median for each date.
    x = np.log(stable)
    x = x - x.groupby([x.index.month, x.index.dayofweek]).transform("median")
    x = x.sub(x.median(axis=1), axis=0)
    corr = x.corr(min_periods=250).to_numpy()
    i, j = np.triu_indices(len(pt), 1)
    pairs = pd.DataFrame(dict(km=dist[i, j], correlation=corr[i, j]))
    pairs["distance_km"] = pd.cut(pairs.km, [0, 10, 25, 50, 100, 250, np.inf], right=False)
    bands = pairs.groupby("distance_km", observed=True).correlation.agg(["count", "median"])
    bands.to_csv(OUT / "spatial_comovement.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), layout="constrained")
    # Colour broad areas; point locations stay local to the licensed pipeline.
    areas = pd.concat(
        [
            regions.rename(columns={"NHSER24NM": "region"})[["geometry", "region"]],
            countries.loc[countries.CTRY24NM != "England"].rename(columns={"CTRY24NM": "region"})[
                ["geometry", "region"]
            ],
        ]
    )
    areas = areas.to_crs(27700).join(summary, on="region")
    areas.plot(
        ax=axes[0],
        column="weekend_ratio",
        cmap="viridis",
        edgecolor="white",
        linewidth=0.5,
        missing_kwds={"color": "#ddd"},
        legend=True,
        legend_kwds={"shrink": 0.65, "label": "Weekend / weekday visits"},
    )
    axes[0].set_axis_off()
    axes[0].set_title("Weekend activity by area")
    s = summary.dropna(subset=["weekend_ratio"]).sort_values("weekend_ratio")
    axes[1].barh(s.index, s.weekend_ratio, color="#286c79")
    axes[1].set_xlabel("Median venue weekend / weekday ratio")
    axes[1].set_title("Coverage-qualified venues")
    fig.text(
        0.02,
        -0.025,
        "2024 NHS venue polygons. Grey areas lack qualifying venues. Visits provided by The Oxford Partnership; SENSE boundary archive.",
        fontsize=8,
    )
    fig.savefig(OUT / "spatial_patterns.pdf", bbox_inches="tight")
    plt.close(fig)
    print(summary.round(3).to_string())
    print(pd.DataFrame(rows).query("neighbors==8").round(3).to_string(index=False))
    print(bands.round(3))


if __name__ == "__main__":
    main()
