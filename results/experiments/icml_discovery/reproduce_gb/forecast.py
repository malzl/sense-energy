"""Generate weekly Chronos-2 joint demand forecasts from local NESO files."""

import argparse
import csv
import hashlib
import json
import os
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

# Set offline and numeric settings before the model or array libraries load.
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
for lib in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

MANIFEST = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
WEEK = 168
N = 28
LEVELS = ((np.arange(N) + 0.5) / N).tolist()
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_hash(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes(order="C")).hexdigest()


def local_day(text):
    """NESO uses ISO dates and English month names with two or four year digits."""
    if text[:4].isdigit():
        return date.fromisoformat(text)
    day, month, year = text.split("-")
    return date(
        int(year) + (2000 if len(year) == 2 else 0), MONTHS.index(month.upper()) + 1, int(day)
    )


def national_demand(folder):
    """Index half-hourly power by elapsed UTC time, with local settlement periods."""
    zone = ZoneInfo("Europe/London")
    spec = MANIFEST["data"]
    first = datetime.fromisoformat(spec["start_utc"])
    last = datetime.fromisoformat(spec["end_utc"])
    step = timedelta(minutes=30)
    demand = np.full((last - first) // step + 1, np.nan)
    days = {}
    for name, details in spec["files"].items():
        f = folder / name
        year = int(f.stem[-4:])
        with f.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                day = local_day(row["SETTLEMENT_DATE"].strip())
                if day.year != year:
                    raise ValueError(f"{name} contains a settlement day from another year")
                if day not in days:
                    mid = datetime(day.year, day.month, day.day, tzinfo=zone)
                    start = mid.astimezone(UTC)
                    end = (mid + timedelta(days=1)).astimezone(UTC)
                    days[day] = (start, (end - start) // step)
                start, count = days[day]
                period = int(row["SETTLEMENT_PERIOD"])
                if not 1 <= period <= count:
                    raise ValueError(f"Invalid period {period} on {day}")
                instant = start + (period - 1) * step
                if instant > last:
                    continue
                pos = (instant - first) // step
                if pos < 0 or np.isfinite(demand[pos]):
                    raise ValueError(f"Unexpected or duplicate half-hour at {instant}")
                if row.get("FORECAST_ACTUAL_INDICATOR", "A").strip() != "A":
                    raise ValueError(f"Expected observed demand at {instant}")
                value = float(row["ND"])
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid ND at {instant}")
                demand[pos] = value
        if file_hash(f) != details["sha256"]:
            print(f"{name} differs from the original CSV. Checking its time-indexed ND values.")
    if not np.isfinite(demand).all() or demand.size != spec["half_hours"]:
        raise ValueError("Incomplete NESO history")
    if array_hash(demand) != spec["nd_sha256"]:
        raise ValueError("Time-indexed demand differs from the archived NESO series")
    print(f"Verified {len(demand):,} half-hours from {first} to {last}")
    return first, demand.reshape(-1, 2).mean(axis=1)


def calendar(folder):
    first, hourly = national_demand(folder)
    monday = first + timedelta(days=(-first.weekday()) % 7)
    if monday.hour or monday.minute:
        raise ValueError("Expected a complete first day")
    start = (monday - first) // timedelta(hours=1)
    weeks = (len(hourly) - start) // WEEK
    y = hourly[start : start + weeks * WEEK].reshape(weeks, WEEK)
    if weeks != 397:
        raise ValueError("Expected 397 complete Monday-to-Sunday weeks")
    # Row i issues at the start of week i+4. It has no context values beyond week i+3.
    context = np.stack([y[i : i + 4].ravel() for i in range(weeks - 4)])
    truth = y[4:]
    np.testing.assert_array_equal(context[1:, -WEEK:], truth[:-1])
    dates = [monday + timedelta(weeks=i) for i in range(4, weeks)]
    for label, lo, hi in (("train", N, N + 52), ("test", N + 52, len(truth))):
        begin = dates[lo]
        end = dates[hi - 1] + timedelta(hours=WEEK - 1)
        if begin != datetime.fromisoformat(
            MANIFEST["forecast"][label + "_start_utc"]
        ) or end != datetime.fromisoformat(MANIFEST["forecast"][label + "_end_utc"]):
            raise ValueError(f"Invalid {label} dates")
        print(f"{label} uses {hi - lo} complete weeks from {begin} to {end}")
    return context, truth


def quantiles(folder, context):
    for name, digest in MANIFEST["checkpoint"]["files"].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f"Checkpoint mismatch for {name}")
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = Chronos2Pipeline.from_pretrained(
        str(folder.resolve()), device_map="cpu", local_files_only=True
    )
    model.model.eval()
    if any(p.device.type != "cpu" for p in model.model.parameters()):
        raise RuntimeError("The checkpoint must run on CPU")
    torch.set_num_threads(4)

    def predict(batch):
        values, _ = model.predict_quantiles(
            torch.tensor(batch[:, None, :], dtype=torch.float32),
            prediction_length=WEEK,
            quantile_levels=LEVELS,
            batch_size=64,
            cross_learning=False,
        )
        return torch.cat(values).numpy().astype("float64")

    with torch.inference_mode():
        forecasts = []
        for i in range(0, len(context), 64):
            block = predict(context[i : i + 64])
            if i == 0:
                drift = np.max(np.abs(block[:1] - predict(context[:1]))) / context[0].mean()
                if drift >= 1.0e-4:
                    raise ValueError("The first forecast is sensitive to batching")
            forecasts.append(block)
            print(f"Computed {i + len(block)} of {len(context)} weekly forecasts", flush=True)
    q = np.concatenate(forecasts)
    if q.shape != (len(context), WEEK, N) or not np.isfinite(q).all():
        raise ValueError("Invalid Chronos-2 quantile array")
    return np.maximum(0.0, np.sort(q, axis=2))


def trajectories(context, truth, q):
    """Restore temporal ranks from the previous 28 completed forecast errors."""
    mean = context.mean(axis=1)
    scale = np.maximum(q[:, :, 24] - q[:, :, 3], 0.01 * mean[:, None])
    errors = (truth - np.median(q, axis=2)) / scale
    h = np.empty((len(q) - N, N, WEEK))
    for i in range(N, len(q)):
        # Invert the chronological stable sorting order separately at each hour.
        order = np.argsort(errors[i - N : i], axis=0, kind="stable")
        values = q[i].T / mean[i]
        np.put_along_axis(h[i - N], order, values, axis=0)
        np.testing.assert_array_equal(np.sort(h[i - N], axis=0), values)
    return h, truth[N:] / mean[N:, None]


def save(folder, h, y, require_exact):
    arrays = {"train": dict(h=h[:52], y=y[:52]), "test": dict(h=h[52:], y=y[52:])}
    for split, data in arrays.items():
        for key, values in data.items():
            ref = MANIFEST["outputs"][split][key]
            if list(values.shape) != ref["shape"] or not np.isfinite(values).all():
                raise ValueError(f"Invalid shape or values in {split}.{key}")
            digest = array_hash(values)
            if digest != ref["sha256"]:
                message = f"Reference hash mismatch for {split}.{key}, got {digest}"
                if require_exact or key == "y":
                    raise ValueError(message)
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            else:
                print(f"{split}.{key} matches the reference exactly")
    folder.mkdir(parents=True, exist_ok=True)
    for split, data in arrays.items():
        dest = folder / (split + ".npz")
        np.savez(dest, **data)
        print(f"Wrote {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("neso", type=Path, help="Directory of historic_demand_YYYY.csv files")
    parser.add_argument("checkpoint", type=Path, help="Local Chronos-2 model directory")
    parser.add_argument("output", type=Path, help="Directory for train.npz and test.npz")
    parser.add_argument(
        "--require-exact", action="store_true", help="Stop on any forecast hash difference"
    )
    args = parser.parse_args()
    context, truth = calendar(args.neso)
    q = quantiles(args.checkpoint, context)
    h, y = trajectories(context, truth, q)
    save(args.output, h, y, args.require_exact)


if __name__ == "__main__":
    main()
