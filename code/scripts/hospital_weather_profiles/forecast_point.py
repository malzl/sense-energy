"""The 30 June 2025 00 UTC ECMWF ensemble at the grid point of Fig. 5f, every three hours.

Dynamical archive of the ECMWF IFS ensemble (0.25 degrees, 51 members, three-hourly steps to
144 h), the source of the seven-day forecasts. Three stages, because the archive reader lives in
another environment:

  .venv/bin/python forecast_point.py point     grid point -> private/forecast_point.json
  <env with dynamical_catalog> ... read        51 members x 17 steps -> private/forecast_point.npz
  .venv/bin/python forecast_point.py check     against the six-hourly local extract
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AGENT = ROOT / "results/experiments/clinical_review/profiles/figure_agent"
HOME = AGENT / "current/fig5_weather/private"
SNAPSHOT = "QCPM2CMWE3EYS2GWN4Y0"  # as in hospital_rolling/stream.py
FIELDS = {
    "t": "temperature_2m",
    "u": "wind_u_10m",
    "v": "wind_v_10m",
    "ssrd": "downward_short_wave_radiation_flux_surface",
    "tp": "precipitation_surface",
}


def point():
    sys.path.insert(0, str(AGENT / "figure3"))
    from _fig3 import study_point

    *_, lat, lon = study_point()
    HOME.mkdir(mode=0o700, exist_ok=True)
    (HOME / "forecast_point.json").write_text(json.dumps([float(lat), float(lon)]))


def read():
    import dynamical_catalog as dc
    import xarray as xr

    lat, lon = json.loads((HOME / "forecast_point.json").read_text())
    repo = dc.get_repository("ecmwf-ifs-ens-forecast-15-day-0-25-degree")
    ds = xr.open_zarr(repo.readonly_session(snapshot_id=SNAPSHOT).store, chunks=None)
    x = ds.sel(latitude=lat, longitude=lon, method="nearest", tolerance=0.01)
    x = x.sel(init_time="2025-06-30T00:00").isel(lead_time=slice(0, 17))
    steps = (x.lead_time.to_numpy() / np.timedelta64(1, "h")).astype(int)
    assert steps.tolist() == list(range(0, 49, 3))
    out = {}
    for k, name in FIELDS.items():
        a = x[name].transpose("ensemble_member", "lead_time").to_numpy().astype(float)
        assert a.shape == (51, 17)
        print(name, ds[name].attrs.get("units"), ds[name].attrs.get("step_type"), a.min(), a.max())
        out[k] = a
    np.savez(HOME / "forecast_point.npz", steps=steps, **out)


def check():
    sys.path.insert(0, str(AGENT / "figure3"))
    import fig3b_traces as old

    f = np.load(HOME / "forecast_point.npz")
    _, local, _ = old.members()
    wind = np.hypot(f["u"], f["v"])
    six = {k: f[k][:, 1:].reshape(51, 8, 2).mean(2) for k in ("ssrd", "tp")}
    pairs = {
        "temperature (C)": (f["t"][:, ::2], local["t"]),
        "wind (m/s)": (wind[:, ::2], local["wind"]),
        "irradiance (W/m2)": (six["ssrd"], local["ssrd"]),
        "precipitation (mm per 6 h)": (six["tp"] * 21_600, local["tp"]),
    }
    for k, (a, b) in pairs.items():
        q = [
            np.abs(np.percentile(a, p, axis=0) - np.percentile(b, p, axis=0)).max()
            for p in (10, 50, 90)
        ]
        print(
            f"{k}: largest difference at p10, p50, p90",
            np.round(q, 3),
            "range",
            np.round([b.min(), b.max()], 2),
        )


{"point": point, "read": read, "check": check}[sys.argv[1]]()
