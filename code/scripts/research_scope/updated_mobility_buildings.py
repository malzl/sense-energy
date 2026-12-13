"""Audit distinct building records, coverage, and associations with recorded visit volumes."""

from zipfile import ZipFile

import geopandas as gp
import pandas as pd
from scipy.stats import spearmanr
from updated_mobility import OUT, ZIP, source, table


def main():
    v, _, _, _ = source()
    rows = []
    with ZipFile(ZIP) as z:
        for sector, tab, gpkg in [
            ("nhs", "nhs_data_2026_04_04", "nhs_polygons_2026_04_04.gpkg"),
            ("unis", "university_data", "university_polygons.gpkg"),
        ]:
            data = table(z, tab)
            key = "building_id"
            numeric = ["floor_area", "annual_electricity_demand_kwh", "annual_gas_demand_kwh"]
            by = data.groupby(key)
            ambiguous = by[["geometry", *numeric]].nunique(dropna=False).gt(1).any(axis=1)
            b = (
                data.loc[data[key].isin(ambiguous.index[~ambiguous])]
                .drop_duplicates(key)
                .dropna(subset=["geometry"])
            )
            points = gp.GeoDataFrame(
                b[[key, *numeric]].copy(), geometry=gp.GeoSeries.from_wkt(b.geometry, crs=4326)
            )
            polygons = gp.read_file(
                "zip://" + str(ZIP) + "!" + gpkg, fid_as_index=True
            ).reset_index()
            if sector == "nhs":
                ids = table(z, "ec_nhs_ids").set_index("merged_poly_id").fid
                polygons["fid"] = polygons.MERGED_POLY_ID.map(ids)
            joined = gp.sjoin(points, polygons[["fid", "geometry"]], predicate="within")
            unique = joined.loc[~joined[key].duplicated(False)]
            stats = dict(
                sector=sector,
                source_rows=len(data),
                distinct_buildings=data[key].nunique(),
                inconsistent_buildings=int(ambiguous.sum()),
                spatially_unique_buildings=len(unique),
                polygons_with_buildings=unique.fid.nunique(),
            )
            if sector == "nhs":
                for k in numeric:
                    unique = unique.assign(**{k: pd.to_numeric(unique[k], errors="coerce")})
                group = unique.groupby("fid")
                sums = (
                    group[numeric]
                    .sum(min_count=1)
                    .where(group[numeric].count().eq(group.size(), axis=0))
                )
                sums["visits"] = v.mean().where(v.count() >= 330)
                for col in numeric:
                    x = sums[[col, "visits"]].dropna().query("visits>0")
                    x = x[x[col] > 0]
                    stats[col + "_valid_polygons"] = len(x)
                    stats[col + "_rank_corr_with_daily_visits"] = spearmanr(
                        x[col], x.visits
                    ).statistic
            rows.append(stats)
    pd.DataFrame(rows).to_csv(OUT / "building_associations.csv", index=False)


if __name__ == "__main__":
    main()
