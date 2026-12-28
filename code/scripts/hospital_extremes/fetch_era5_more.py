"""ERA5 hourly wind, dew point and precipitation for the event months of fetch_era5_box.py, and the cold spell of
February and March 2018 with all variables. The request holds only a box around England, never a site."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cdsapi
from fetch_era5_box import MONTHS, OUT

MORE = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "total_precipitation",
]
BOTH = ["2m_temperature", "surface_solar_radiation_downwards"]


def get(job):
    y, m, names, tag = job
    f = OUT / f"era5_{y}{m:02d}{tag}.nc"
    if f.exists():
        return
    part = Path(str(f) + ".part")
    cdsapi.Client(quiet=True).retrieve(
        "reanalysis-era5-single-levels",
        dict(
            product_type=["reanalysis"], variable=names, year=[str(y)], month=[f"{m:02d}"],
            day=[f"{d:02d}" for d in range(1, 32)], time=[f"{h:02d}:00" for h in range(24)],
            area=[56, -6.25, 49.75, 2.25], data_format="netcdf", download_format="zip",
        ),
        str(part),
    )  # fmt: skip
    part.rename(f)
    print(f.name, f.stat().st_size // 1024, "KiB", flush=True)


if __name__ == "__main__":
    jobs = [(2018, m, BOTH, "") for m in (2, 3)] + [
        (y, m, MORE, "_more") for y, m in [*MONTHS, (2018, 2), (2018, 3)]
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, jobs))
    print("FINISHED", flush=True)
