"""ERA5 hourly temperature and irradiance for a box around England: summers 2022 and 2026, December 2010.

These are the events of the storylines. The request holds only the box, never a site.
"""

import sys
from pathlib import Path

import cdsapi

OUT = Path("/dev/shm/sense-extremes-1018/era5")
MONTHS = (
    [(2026, m) for m in (6, 7, 8, 9)]
    + [(2022, m) for m in (6, 7, 8, 9)]
    + [(2010, 11), (2010, 12), (2011, 1), (2011, 2)]
)
MONTHS += [(2025, 7), (2026, 5)]  # overlap with the site table, to check the extraction


def main():
    c = cdsapi.Client(quiet=True)
    for y, m in MONTHS:
        f = OUT / f"era5_{y}{m:02d}.nc"
        if f.exists():
            continue
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": ["reanalysis"],
                "variable": ["2m_temperature", "surface_solar_radiation_downwards"],
                "year": [str(y)],
                "month": [f"{m:02d}"],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "area": [56, -6.25, 49.75, 2.25],
                "data_format": "netcdf",
                "download_format": "zip",
            },
            str(f) + ".part",
        )
        Path(str(f) + ".part").rename(f)
        print(f.name, f.stat().st_size // 1024, "KiB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
