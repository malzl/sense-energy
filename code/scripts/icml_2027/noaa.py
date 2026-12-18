"""Public GHCNh 2025 hourly air temperatures, from https://registry.opendata.aws/noaa-ghcnh/.

Download the pinned sample with `python noaa.py --fetch`. Use `load()` offline.
The initial deterministic selection reads only public S3 listing metadata.
Accessed 2026-12-18. See sections III, IV and VI of the NOAA manual at
https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh_DOCUMENTATION.pdf
for UTC timestamps, dry-bulb air temperature in Celsius and source QC flags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = "https://noaa-ghcnh-pds.s3.amazonaws.com/"
PREFIX = "hourly/access/by-year/2025/parquet/GHCNh_"
MANIFEST = Path(__file__).with_name("noaa_manifest.json")
CACHE = Path("/tmp/sense-icml27-noaa")
SALT = "icml27-noaa-ghcnh-usw-2025-v1"
COUNT = 64
LOW, HIGH = 600000, 1600000
MANIFEST_SHA = "26b6663861aacd864e5e13954b261307fbc38791732e52e8530f6acea67569d4"
INDEX_SHA = "c02d767a44962cae7a562b82702626131475582b65f4cd67733fff83007ca3ad"
CASES_SHA = "4758d5b8e65c94f93d02cdb0815c58f4eb42ac86625d59f4dec0ea72b439dc79"
SHIFTS = (-399, -63, 0, 1, 15, 16, 63)
HOURS = 365 * 24


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def request(key, limit, headers=None):
    req = urllib.request.Request(ROOT + key, headers=headers or {})
    for wait in (0, 1, 3):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=30) as f:
                if f.geturl() != ROOT + key or f.status != 200:
                    raise ValueError("Unexpected NOAA response")
                raw = f.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError("Unexpected NOAA response length")
                return raw, f.headers
        except OSError:
            if wait == 3:
                raise
    raise RuntimeError


def station_order(key):
    return sha((SALT + "\n" + key).encode("ascii"))


def catalogue():
    """Reconstruct the initial selection for comparison, never silently change the sample."""
    params = {"list-type": 2, "prefix": PREFIX + "USW"}
    eligible = {}
    while True:
        body, _ = request("?" + urllib.parse.urlencode(params), 1_000_000)
        page = ET.fromstring(body)
        for obj in page.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            station = key.removeprefix(PREFIX).removesuffix("_2025.parquet")
            if not re.fullmatch("USW[0-9]{8}", station):
                continue
            assert key == PREFIX + station + "_2025.parquet"
            size = int(obj.findtext("{*}Size"))
            if LOW <= size <= HIGH:
                assert station not in eligible
                eligible[station] = {
                    "station": station,
                    "size": size,
                    "etag": obj.findtext("{*}ETag").strip('"'),
                    "modified": obj.findtext("{*}LastModified"),
                }
        if page.findtext("{*}IsTruncated") == "false":
            break
        params["continuation-token"] = page.findtext("{*}NextContinuationToken")
        assert params["continuation-token"]
    ordered = [eligible[s] for s in sorted(eligible, key=station_order)]
    if len(ordered) < COUNT:
        raise ValueError("Not enough stations")
    return dict(
        bucket=ROOT,
        prefix=PREFIX,
        salt=SALT,
        min_bytes=LOW,
        max_bytes=HIGH,
        eligible=len(ordered),
        eligible_sha256=sha(json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()),
        records=ordered[:COUNT],
    )


def path_of(row):
    if not re.fullmatch(r"USW[0-9]{8}", row["station"]) or not LOW <= row["size"] <= HIGH:
        raise ValueError("Invalid NOAA entry")
    return CACHE / (row["station"] + ".parquet")


def fetch_one(row):
    dst = path_of(row)
    if dst.exists():
        raw = dst.read_bytes()
    else:
        key = PREFIX + row["station"] + "_2025.parquet"
        raw, headers = request(key, row["size"], {"If-Match": '"' + row["etag"] + '"'})
        if headers["ETag"].strip('"') != row["etag"]:
            raise ValueError("NOAA object ETag changed")
    if len(raw) != row["size"] or not (raw.startswith(b"PAR1") and raw.endswith(b"PAR1")):
        raise ValueError("Invalid station file")
    digest = sha(raw)
    if row["sha256"] != digest:
        raise ValueError("Pinned NOAA object changed")
    if not dst.exists():
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(dst)


def manifest():
    raw = MANIFEST.read_bytes()
    if sha(raw) != MANIFEST_SHA:
        raise ValueError("NOAA manifest changed")
    doc = json.loads(raw)
    stations = [r["station"] for r in doc["records"]]
    assert stations == sorted(set(stations), key=station_order) and len(stations) == COUNT
    return doc


def fetch():
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    if CACHE.is_symlink() or CACHE.stat().st_mode & 0o077:
        raise ValueError("Use a private NOAA cache directory")
    doc = manifest()
    records = doc["records"]
    size = sum(r["size"] for r in records)
    if len(records) != COUNT or size > 100_000_000:
        raise ValueError("Unexpected sample size")
    print("Eligible", doc["eligible"], "sample", len(records), "bytes", size, flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch_one, records))
    print("Verified", len(records), "station downloads")


def hourly(record):
    """Keep the last valid report within each UTC hour. Empty hours remain missing."""
    data = path_of(record).read_bytes()
    if len(data) != record["size"] or sha(data) != record["sha256"]:
        raise ValueError("Pinned NOAA file changed")
    columns = [
        "STATION",
        "DATE",
        "temperature",
        "temperature_Source_Code",
        "temperature_Quality_Code",
    ]
    df = pq.ParquetFile(BytesIO(data)).read(columns=columns, use_threads=False).to_pandas()
    assert df.STATION.eq(record["station"]).all()
    ts = pd.DatetimeIndex(pd.to_datetime(df.DATE, utc=True))
    assert ts.is_monotonic_increasing and ts.is_unique and (ts.year == 2025).all()
    ix = ((ts.dayofyear - 1) * 24 + ts.hour).to_numpy()
    assert ix.min() >= 0 and ix.max() < HOURS
    obs = df.temperature.to_numpy(dtype=float)
    qc = df.temperature_Quality_Code
    source = df.temperature_Source_Code
    # Keep unflagged data or the source-specific good/passed codes. A blank
    # code means no flag was supplied and does not guarantee independent QC.
    good = qc.isna() | ((source == "343") & (qc == "5")) | ((source == "223") & (qc == "1"))
    available = np.isfinite(obs) & (obs != -9999)
    keep = available & good.fillna(False).to_numpy(dtype=bool)
    last = np.flatnonzero(keep)
    last = last[~pd.Index(ix[last]).duplicated(keep="last")]
    series = np.full(HOURS, np.nan)
    series[ix[last]] = obs[last]
    return series, np.array([len(df), available.sum(), keep.sum(), len(last)])


def load(report=False):
    """Return a float array [8760, 64] plus anonymous integer station groups."""
    cols, counts = zip(*(hourly(r) for r in manifest()["records"]), strict=True)
    y = np.column_stack(cols)
    if report:
        print("Reports, nonmissing, QC retained, observed hours", np.sum(counts, axis=0).tolist())
    return y, np.arange(COUNT)


def cases(y):
    """Return zero-based first forecast hours and station columns in chronological order."""
    assert y.shape == (HOURS, COUNT)
    # The largest shift still requires 63 consecutive labels after its new origin.
    hours = np.arange(864, HOURS - max(SHIFTS) - 63 + 1, 28 * 48)
    ptr = np.repeat(hours, COUNT)
    j = np.tile(np.arange(COUNT), len(hours))
    good = np.ones(len(ptr), dtype=bool)
    for shift in SHIFTS:
        key = ptr[:, None] + shift + np.arange(-336, 63)
        assert key.min() >= 0 and key.max() < HOURS
        present = np.isfinite(y[key, j[:, None]])
        good &= (present[:, :336].sum(1) >= 269) & present[:, 336:].all(1)
    # The -63 arm's complete labels include all of the last 48 pre-issue slots.
    assert np.isfinite(y[ptr[good, None] + np.arange(-48, 0), j[good, None]]).all()
    return ptr[good], j[good]


def audit():
    y, _ = load(report=True)
    ptr, j = cases(y)
    print("Eligible cases, dates, stations", len(ptr), len(set(ptr)), len(set(j)))
    print("Missing grid positions", y.size - np.isfinite(y).sum())
    # ASCII, zero-based indices, chronological then station order, LF after every row.
    index = sha(
        "".join(
            f"{i},{r['station']},{r['sha256']}\n" for i, r in enumerate(manifest()["records"])
        ).encode("ascii")
    )
    digest = sha("".join(f"{t},{i}\n" for t, i in zip(ptr, j, strict=True)).encode("ascii"))
    if index != INDEX_SHA or digest != CASES_SHA:
        raise ValueError("NOAA station order or eligible cases changed")
    print("Station index SHA256", index)
    print("Eligible cases SHA256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--check-listing",
        action="store_true",
        help="Compare the live S3 listing to the selection at download time",
    )
    args = parser.parse_args()
    if args.check_listing:
        original = manifest()
        current = catalogue()
        if current["eligible_sha256"] != original["eligible_sha256"] or any(
            item != {k: row[k] for k in item}
            for item, row in zip(current["records"], original["records"], strict=True)
        ):
            raise ValueError("Live catalogue changed. The pinned sample is unchanged.")
        print("Original sampling frame verified")
    if args.fetch:
        fetch()
    audit()
