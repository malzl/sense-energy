"""National panel of daily visits: 625 NHS areas in 2024 with position, estate, visitors and weather.

Source: The Oxford Partnership, aggregate mobile data visitation (updated_mobility.zip): daily counts,
area boundaries, travel distance, age and income of visitors. Estate: ERIC 2024/25 sites inside each
boundary. Weather: ERA5 at the nearest of 275 hospital positions.

Writes code/data/interim/visit_areas.parquet (one row per area) and visit_area_days.parquet (private,
git-ignored). Import ``areas`` and ``days`` from here. No area is named in any output.
"""

import sys
from pathlib import Path
from zipfile import ZipFile

import geopandas as gp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for p in ("code/scripts/research_scope", "code/src", "code/scripts/hospital_weather_profiles"):
    sys.path.insert(0, str(ROOT / p))
from national import TYPES  # noqa: E402
from updated_mobility import ZIP, source, table  # noqa: E402

INTERIM = ROOT / "code/data/interim"
EXPLORE_DATA = (
    ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/explore/data"
)
WEATHER = [
    "t_mean",
    "t_min",
    "t_max",
    "precip_mm",
    "snow_mm_we",
    "wind_mean",
    "rh_mean",
    "solar_kwh_m2",
]


def build():
    counts = source()[0]
    with ZipFile(ZIP) as z:
        ids = table(z, "ec_nhs_ids")
        extra = {
            k: table(z, f"ec_nhs_{k}") for k in ("travel_distance", "agebands", "income", "styles")
        }
    poly = gp.read_file("zip://" + str(ZIP) + "!nhs_polygons_2026_04_04.gpkg").merge(
        ids, left_on="MERGED_POLY_ID", right_on="merged_poly_id", validate="1:1"
    )
    poly = poly.to_crs(27700).set_index("fid").sort_index()
    a = pd.DataFrame({"x": poly.centroid.x, "y": poly.centroid.y, "hectares": poly.area / 1e4})
    for k, t in extra.items():
        key = "fid" if "fid" in t else t.columns[0]
        print(k, t.shape, list(t.columns))
        t = t.drop_duplicates(key).set_index(key).select_dtypes("number")
        a = a.join(t.add_prefix(k[:3] + "_"))
    e = pd.read_parquet(INTERIM / "eric_2024_25_site.parquet")
    e = e[e.latitude.notna()]
    pts = gp.GeoDataFrame(e, geometry=gp.points_from_xy(e.longitude, e.latitude), crs=4326).to_crs(
        27700
    )
    j = gp.sjoin(pts, poly[["geometry"]], predicate="within")
    fid = "fid" if "fid" in j else "index_right"
    j["kwh"] = j.elec_kwh + j.chp_elec_output_kwh.fillna(0) - j.exported_elec_kwh.fillna(0)
    j["kind"] = j.site_type.map(TYPES)
    big = j.sort_values("gia_m2", ascending=False).drop_duplicates(fid).set_index(fid)
    g = j.groupby(fid)
    a["sites"] = g.size()
    a["gia"] = g.gia_m2.sum(min_count=1)
    a["kwh"] = g.kwh.sum(min_count=1)
    a["complete"] = g.apply(lambda s: bool((s.kwh.gt(0) & s.gia_m2.gt(0)).all()))
    a = a.join(
        big[
            ["kind", "trust_code", "commissioning_region", "mean_build_year", "chp_elec_output_kwh"]
        ]
    )
    # region of areas without an estates record: nearest estates site
    xy, q = np.c_[pts.geometry.x, pts.geometry.y], a[["x", "y"]].to_numpy()
    near = np.hypot(q[:, None, 0] - xy[None, :, 0], q[:, None, 1] - xy[None, :, 1])
    a["region"] = pts.commissioning_region.to_numpy()[near.argmin(1)]
    pos = pd.concat(
        [pd.read_parquet(INTERIM / f"eric_{y}_site.parquet") for y in ("2024_25", "2025_26")]
    )
    pos = (
        pos[["site_code", "latitude", "longitude"]]
        .dropna()
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    w = pd.read_parquet(
        INTERIM / "weather_daily.parquet",
        columns=["site_code", "date", *WEATHER],
        filters=[
            ("date", ">=", pd.Timestamp("2024-01-01")),
            ("date", "<=", pd.Timestamp("2024-12-31")),
        ],
    )
    pos = pos.loc[pos.index.intersection(w.site_code.unique())]
    p = gp.GeoSeries(gp.points_from_xy(pos.longitude, pos.latitude), crs=4326).to_crs(27700)
    dist = np.hypot(q[:, None, 0] - p.x.to_numpy(), q[:, None, 1] - p.y.to_numpy())
    a["weather_site"], a["weather_km"] = pos.index.to_numpy()[dist.argmin(1)], dist.min(1) / 1e3
    a["median_visits"], a["days"] = counts.median(), counts.notna().sum()
    d = counts.rename_axis("date").rename_axis("fid", axis=1).stack().rename("visits").reset_index()
    d = (
        d.merge(a[["weather_site"]].reset_index(), on="fid")
        .merge(w, left_on=["weather_site", "date"], right_on=["site_code", "date"])
        .drop(columns=["weather_site", "site_code"])
    )
    a.reset_index().to_parquet(INTERIM / "visit_areas.parquet")
    d.to_parquet(INTERIM / "visit_area_days.parquet")
    print(a.shape, d.shape)
    return a, d


def areas():
    return pd.read_parquet(INTERIM / "visit_areas.parquet").set_index("fid")


def days():
    return pd.read_parquet(INTERIM / "visit_area_days.parquet")


if __name__ == "__main__":
    build()
