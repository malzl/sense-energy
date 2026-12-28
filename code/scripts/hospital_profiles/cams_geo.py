"""Verify site matches to CAMS cell centres locally. Export only aggregate geography checks."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
GEO = ROOT / "code/data/geo/sites_geo.parquet"
OUTPUT = ROOT / "results/experiments/clinical_review/profiles/pollen/geo.csv"
RADIUS_KM = 6371.0088


def check_grid(r, lat, lon, output=OUTPUT):
    """Return latitude and longitude indices in roster order and one site index per cell.

    Accept one-dimensional latitude and longitude coordinate vectors in grid order.
    Use output=None to skip writing the aggregate QC table.
    """
    assert r.site.is_unique
    site = pd.read_parquet(GEO, columns=["site_code", "latitude", "longitude"])
    coords = site.set_index("site_code", verify_integrity=True).loc[r.site]
    sy = coords.latitude.to_numpy(float)
    sx = coords.longitude.to_numpy(float)
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    assert lat.ndim == lon.ndim == 1 and min(len(lat), len(lon)) > 1
    assert np.isfinite(np.r_[sy, sx, lat, lon]).all()
    assert np.all(np.abs(np.r_[sy, lat]) <= 90)
    # CAMS uses a 0.1-degree grid and can cross the Greenwich meridian in 0..360.
    np.testing.assert_allclose(np.abs(np.diff(lat)), 0.1, atol=1e-4)
    np.testing.assert_allclose(np.abs((np.diff(lon) + 180) % 360 - 180), 0.1, atol=1e-4)
    dy = lat[None, :] - sy[:, None]
    dx = (lon[None, :] - sx[:, None] + 180) % 360 - 180
    ay = np.abs(dy).argmin(axis=1)
    ax = np.abs(dx).argmin(axis=1)

    # Exhaustive spherical search over every latitude-longitude pair.
    hlat = np.sin(np.deg2rad(dy) / 2) ** 2
    hlon = np.sin(np.deg2rad(dx) / 2) ** 2
    weight = np.cos(np.deg2rad(sy[:, None])) * np.cos(np.deg2rad(lat[None, :]))
    hav = hlat[:, :, None] + weight[:, :, None] * hlon[:, None, :]
    nearest = np.argmin(hav.reshape(len(r), -1), axis=1)
    ilat, ilon = np.unravel_index(nearest, (len(lat), len(lon)))
    ix = np.arange(len(r))
    distance = 2 * RADIUS_KM * np.arcsin(np.sqrt(np.clip(hav[ix, ilat, ilon], 0, 1)))
    # Fail on missing regional coverage, even if a nearest point can still be found.
    yerr = np.abs(dy[ix, ilat])
    xerr = np.abs(dx[ix, ilon])
    assert yerr.max() <= 0.0501 and xerr.max() <= 0.0501
    _, unique_site_indices, counts = np.unique(nearest, return_index=True, return_counts=True)
    assert counts.sum() == len(r)
    if output is not None:
        row = dict(
            sites=len(r),
            grid_rows=len(lat),
            grid_columns=len(lon),
            distinct_cells=len(counts),
            single_site_cells=int((counts == 1).sum()),
            shared_cells=int((counts > 1).sum()),
            sites_sharing=int(counts[counts > 1].sum()),
            max_sites_per_cell=int(counts.max()),
            axis_disagreements=int(((ilat != ay) | (ilon != ax)).sum()),
            mean_km=distance.mean(),
            median_km=np.median(distance),
            p95_km=np.quantile(distance, 0.95),
            max_km=distance.max(),
            max_abs_dlat_deg=yerr.max(),
            max_abs_dlon_deg=xerr.max(),
        )
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(output, index=False, float_format="%.8g")
    return ilat, ilon, unique_site_indices
