"""CERRA on its native 5.5 km Lambert grid at the panel's sites: one month per request, site
points kept, raw field deleted. A secondary route: the primary CERRA series comes from the
time-series service (cerra_tiles.py), which is regridded to 0.05 degrees.

Dataset ``reanalysis-cerra-single-levels`` (Copernicus Climate Change Service): analyses every
3 hours (00, 03 ... 21 UTC). A request asks for one calendar month of ``2m_temperature`` and
``2m_relative_humidity`` at the eight analysis times; the whole European domain arrives as
GRIB (the Lambert grid takes no area subset). On 9 December 2026 each month waited 5 to 15
hours in the queue (tape archive), so only June and July 2025 were taken this way: they check
the regridded series against the native grid (resolution_tests.native_check). The module also
holds the request helpers that cerra_tiles.py and grid_heights.py use (sequential requests,
re-attaching to a job of this account with the same request).

Site points are taken locally: the nearest native grid point (great-circle distance on the
grid's own latitude and longitude arrays) to each site's postcode centroid. No site name, code
or position is sent to the Climate Data Store.

Safety: each download lands in a new, empty directory under ``.../cerra/raw`` and is read by
this script, which must run as ``python -I``; free space is checked before each request; one
month is on disk at a time; requests go one at a time (ECMWF's data-store protection measures
ask for sequential requests): a month re-attaches to a matching job if one exists, and a new
month is submitted only when no CERRA job of the account is queued or running.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 19 \
        .venv/bin/python -I code/scripts/drivers/weather/cerra_fetch.py fetch --months 2025-06 2025-07

Writes ``code/data/external/weather/cerra/sites/<YYYY-MM>.parquet`` (site_code, datetime UTC,
t2m degC, rh2m %), ``.../cerra/points.parquet`` (site, native grid point and distance) and, on
``build``, ``code/data/interim/cerra_sites_native.parquet``.

Contains modified Copernicus Climate Change Service information (CERRA, CC BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from sense_energy.config import EXTERNAL_DIR, GEO_DIR, INTERIM_DIR
from sense_energy.logging_utils import get_logger

logger = get_logger("cerra_fetch")

DATASET = "reanalysis-cerra-single-levels"
VARIABLES = {"2m_temperature": "t2m", "2m_relative_humidity": "rh2m"}
TIMES = [f"{h:02d}:00" for h in range(0, 24, 3)]
FIRST, LAST = "2022-12", "2026-05"
TEST_FIRST = "2025-06"
BASE = EXTERNAL_DIR / "weather" / "cerra"
RAW = BASE / "raw"
SITES_DIR = BASE / "sites"
POINTS = BASE / "points.parquet"
LOG = BASE / "fetch_log.jsonl"
OUT = INTERIM_DIR / "cerra_sites_native.parquet"
MIN_FREE_GB = 45.0  # stop with a margin above the 40 GB floor


def months() -> list[str]:
    """Test year first, then every earlier month backwards."""
    allm = [str(p) for p in pd.period_range(FIRST, LAST, freq="M")]
    test = [m for m in allm if m >= TEST_FIRST]
    rest = [m for m in allm if m < TEST_FIRST][::-1]
    return test + rest


def request(month: str, days: list[str] | None = None, times: list[str] | None = None) -> dict:
    p = pd.Period(month, freq="M")
    return {
        "variable": list(VARIABLES),
        "level_type": "surface_or_atmosphere",
        "data_type": ["reanalysis"],
        "product_type": "analysis",
        "year": [str(p.year)],
        "month": [f"{p.month:02d}"],
        "day": days or [f"{d:02d}" for d in range(1, p.days_in_month + 1)],
        "time": times or TIMES,
        "data_format": "grib",
    }


def free_gb() -> float:
    return shutil.disk_usage("/").free / 1e9


def site_positions() -> pd.DataFrame:
    g = pd.read_parquet(
        GEO_DIR / "sites_geo.parquet", columns=["site_code", "latitude", "longitude"]
    )
    return g.dropna().drop_duplicates("site_code").reset_index(drop=True)


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def nearest_points(glat: np.ndarray, glon: np.ndarray, sites: pd.DataFrame) -> pd.DataFrame:
    """Flat index of the nearest grid point to each site, with its distance in km."""
    from scipy.spatial import cKDTree

    glon = np.where(glon > 180, glon - 360, glon)
    tree = cKDTree(_xyz(glat.ravel(), glon.ravel()))
    chord, idx = tree.query(_xyz(sites.latitude.to_numpy(), sites.longitude.to_numpy()))
    km = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))
    return sites.assign(
        flat=idx,
        grid_lat=glat.ravel()[idx],
        grid_lon=glon.ravel()[idx],
        distance_km=km,
    )


def sniff(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(8)
    if head.startswith(b"GRIB"):
        return "grib"
    if head.startswith(b"\x89HDF") or head.startswith(b"CDF"):
        return "netcdf"
    if head.startswith(b"PK"):
        return "zip"
    return "unknown"


def extract_grib(path: Path, sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk the GRIB messages with eccodes; keep the site points of each field."""
    import eccodes

    rows, points = [], None
    with path.open("rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                short = eccodes.codes_get(gid, "shortName")
                date = eccodes.codes_get(gid, "validityDate")
                hhmm = eccodes.codes_get(gid, "validityTime")
                if points is None:
                    ni = eccodes.codes_get(gid, "Nx")
                    nj = eccodes.codes_get(gid, "Ny")
                    glat = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni)
                    glon = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni)
                    points = nearest_points(glat, glon, sites)
                    flat = points.flat.to_numpy()
                values = eccodes.codes_get_values(gid)
                missing = eccodes.codes_get(gid, "missingValue")
            finally:
                eccodes.codes_release(gid)
            v = values[flat].astype("float64")
            v[v == missing] = np.nan
            when = pd.Timestamp(f"{date:08d}{hhmm:04d}", tz="UTC")
            rows.append(pd.DataFrame({"site_code": points.site_code, "datetime": when, short: v}))
    if not rows:
        raise ValueError(f"{path.name}: no GRIB messages")
    long = pd.concat(rows, ignore_index=True)
    names = [c for c in long.columns if c not in ("site_code", "datetime")]
    wide = long.groupby(["site_code", "datetime"], as_index=False)[names].first()
    return wide, points


def tidy(wide: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"site_code": wide.site_code, "datetime": wide.datetime})
    t = wide["2t"] if "2t" in wide else wide["t2m"]
    out["t2m"] = (t - 273.15).astype("float32")
    rh = next(wide[c] for c in ("2r", "r2", "rh2m", "r") if c in wide)
    out["rh2m"] = rh.astype("float32")
    return out


def log_event(**kw) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"at": pd.Timestamp.now(tz="UTC").isoformat(), **kw}) + "\n")


def datastore():
    """The Climate Data Store client of ecmwf-datastores (behind cdsapi), bound to .env."""
    from ecmwf.datastores import Client

    from sense_energy.config import SECRETS

    if not SECRETS.cdsapi_key:
        raise RuntimeError("CDSAPI_KEY is not set")
    return Client(url=SECRETS.cdsapi_url, key=SECRETS.cdsapi_key, progress=False)


ACTIVE = ["accepted", "running"]


def own_jobs(client, status=None, dataset: str = DATASET) -> list:
    """Remotes of this account's jobs on ``dataset`` (newest first)."""
    jobs = client.get_jobs(limit=50, status=status or ACTIVE + ["successful"])
    out = []
    for rid in jobs.request_ids:
        r = client.get_remote(rid)
        if r.collection_id == dataset:
            out.append(r)
    return out


def job_for(client, req: dict, dataset: str = DATASET):
    """An existing job of this account with the same request, if one is queued, running or
    finished (re-attaching keeps the queue place and avoids a second submission)."""
    unordered = ("variable", "year", "month", "day", "time", "product_type")
    ordered = ("area", "date", "data_format", "location")

    def norm(v):
        num = (int, float, np.integer, np.floating)
        return [f"{x:.4f}" if isinstance(x, num) else str(x) for x in np.atleast_1d(v)]

    def same(q):
        return all(
            sorted(norm(q.get(k, []))) == sorted(norm(req.get(k, []))) for k in unordered
        ) and all(norm(q.get(k, [])) == norm(req.get(k, [])) for k in ordered)

    for r in own_jobs(client, dataset=dataset):
        if same(r.request):
            return r
    return None


def wait_until_idle(client, poll_s: int = 60) -> None:
    """Submit sequentially (ECMWF asks for no parallel requests): wait while any CERRA job of
    this account is queued or running."""
    while any(r.status in ACTIVE for r in own_jobs(client, status=ACTIVE)):
        time.sleep(poll_s)


def obtain(client, req: dict, target: Path, dataset: str = DATASET) -> str:
    """Re-attach to a matching job or submit one when none of ours is active; download."""
    r = job_for(client, req, dataset)
    how = "re-attached"
    if r is None:
        if dataset == DATASET:
            wait_until_idle(client)
        r = client.submit(dataset, req)
        how = "submitted"
    r.download(str(target))
    return how


def fetch_month(month: str, client, sites: pd.DataFrame) -> str:
    target = SITES_DIR / f"{month}.parquet"
    if target.exists():
        return "present"
    free = free_gb()
    if free < MIN_FREE_GB:
        log_event(month=month, status="stopped", free_gb=round(free, 1))
        raise SystemExit(f"free space {free:.1f} GB below {MIN_FREE_GB} GB; stopping")
    raw = RAW / f"{month}-{uuid.uuid4().hex[:8]}"
    raw.mkdir(parents=True, exist_ok=False)  # a new, empty directory for each download
    file = raw / "download.bin"
    t0 = time.time()
    try:
        how = obtain(client, request(month), file)
        size = file.stat().st_size
        waited = time.time() - t0
        kind = sniff(file)
        if kind != "grib":
            raise ValueError(f"{month}: delivered {kind}, expected GRIB")
        wide, points = extract_grib(file, sites)
        data = tidy(wide)
        SITES_DIR.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        data.to_parquet(tmp, index=False)
        tmp.rename(target)
        if not POINTS.exists():
            points.drop(columns="flat").to_parquet(POINTS, index=False)
        log_event(
            month=month,
            status="ok",
            job=how,
            bytes=size,
            seconds=round(time.time() - t0, 1),
            seconds_to_download=round(waited, 1),
            rows=len(data),
            times=int(data.datetime.nunique()),
            free_gb=round(free_gb(), 1),
        )
        logger.info(
            "%s: %.2f GB in %.0f s, %d rows", month, size / 1e9, time.time() - t0, len(data)
        )
        return "ok"
    finally:
        shutil.rmtree(raw, ignore_errors=True)


def fetch(only: list[str] | None = None) -> None:
    """One month at a time, in order; a failed month is logged and the next one follows."""
    sites = site_positions()
    todo = [m for m in (only or months()) if not (SITES_DIR / f"{m}.parquet").exists()]
    logger.info("CERRA: %d months to fetch; free %.0f GB", len(todo), free_gb())
    client = datastore()
    for m in todo:
        try:
            status = fetch_month(m, client, sites)
        except SystemExit:
            raise
        except Exception as exc:  # one month must not stop the rest
            log_event(month=m, status="failed", error=str(exc)[:300])
            logger.error("%s failed: %s", m, exc)
            status = "failed"
        print(m, status, flush=True)
        if m == todo[0] and not (BASE / "site_heights.parquet").exists():
            sys.path.insert(0, str(Path(__file__).resolve().parent))  # this script's folder
            import grid_heights  # the one-field orography request, in sequence

            try:
                grid_heights.run(client)
            except Exception as exc:  # the heights are a check; the months go on
                log_event(month="orography", status="failed", error=str(exc)[:300])


def build() -> None:
    files = sorted(SITES_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no CERRA site files; run fetch first")
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d.drop_duplicates(["site_code", "datetime"]).sort_values(["site_code", "datetime"])
    pts = pd.read_parquet(POINTS)[["site_code", "grid_lat", "grid_lon", "distance_km"]]
    d = d.merge(pts[["site_code", "distance_km"]], on="site_code", how="left")
    d["distance_km"] = d["distance_km"].astype("float32")
    d.to_parquet(OUT, index=False, compression="zstd")
    print(
        f"wrote {OUT} rows={len(d)} sites={d.site_code.nunique()} months={len(files)} "
        f"first={d.datetime.min()} last={d.datetime.max()}"
    )


if __name__ == "__main__":
    if sys.flags.isolated != 1:
        raise SystemExit("run with python -I: downloads are untrusted")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fetch", "build"))
    ap.add_argument("--months", nargs="*")
    args = ap.parse_args()
    fetch(args.months) if args.stage == "fetch" else build()
