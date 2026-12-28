"""Chronos-3 Large on separate daily series of maximum, minimum and total imports.

Run the forecast stage with chronos-forecasting 3.0.0, using a scratch path
outside the repository. The scoring stage reads scratch predictions and exports
only aggregate tables. Dates use the panel's Europe/London local convention.
"""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import DAYS, OUT, load_panel  # noqa: E402
from foundation import load, snapshot  # noqa: E402

DEST = OUT.parent / "clinical_review/profiles/daily"
TARGETS = ("maximum", "minimum", "total")
UNITS = ("kW", "kW", "kWh")
HORIZON = 7


def aggregates(half_hours):
    """48 half-hourly import energies in kWh, with demand expressed in kW."""
    assert half_hours.shape[-1] == 48
    return np.stack(
        [
            2 * half_hours.max(-1),
            2 * half_hours.min(-1),
            half_hours.sum(-1, dtype="float64"),
        ],
        axis=-1,
    )


def daily_panel():
    a, roster = load_panel()
    dates = pd.DatetimeIndex(a["day"][::48])
    assert dates.equals(pd.date_range(dates[0], dates[-1]))
    assert roster.j.tolist() == list(range(77))
    y = a["y"].reshape(-1, 48, len(roster)).transpose(0, 2, 1)
    complete = np.isfinite(y).all(-1) & ~a["clock_change"][::48, None]
    daily = aggregates(y)
    daily[~complete] = np.nan  # Preserve spacing, including incomplete and clock-change days.
    assert np.array_equal(np.isfinite(daily).all(-1), complete)
    start, stop = dates.get_indexer(pd.to_datetime(DAYS["test"]))
    assert HORIZON < start < stop < len(dates)
    origins = np.arange(start - HORIZON, stop)
    assert complete[: origins[0]].any(0).all()
    return dates, daily, origins, roster, a


def forecast(path, batch, pilot):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Keep per-case predictions outside the repository")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    dates, daily, origins, roster, _ = daily_panel()
    model = load("large")
    levels = np.asarray(model.quantiles)
    assert model.model_context_length == 32768 and origins.max() < model.model_context_length
    assert len(levels) == 103 and (levels[0], levels[-1]) == (0.001, 0.999)
    n_total = len(origins) * len(roster) * len(TARGETS)
    assert n_total == 80388
    # Each row ends on the day before issue, including trailing gaps. Model
    # horizon index 0 is the still-open issue day and is discarded.
    ix = np.arange(n_total)
    if pilot:
        ix = ix[-batch * 9 :]
    i, j, k = np.unravel_index(ix, (len(origins), len(roster), len(TARGETS)))
    x = daily.astype("float32")
    raw = np.empty((len(ix), HORIZON, len(levels)), dtype="float32")
    signature = hashlib.sha256(x.tobytes() + origins.tobytes() + levels.tobytes()).hexdigest()
    checkpoint = path.with_suffix(".partial.npz")
    first = 0
    if not pilot:
        path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                assert saved["signature"] == signature and saved["batch"] == batch
                assert saved["revision"] == snapshot("large").name
                prior = saved["raw"]
                first = len(prior)
                assert first % batch == 0 and np.isfinite(prior).all()
                raw[:first] = prior
                print("Resuming after", first, "forecasts", flush=True)
    started = time.monotonic()
    n0 = 0
    with torch.inference_mode():
        for b in range(first, len(ix), batch):
            sl = slice(b, b + batch)
            items = [
                x[: origins[d], s, t].copy() for d, s, t in zip(i[sl], j[sl], k[sl], strict=True)
            ]
            prediction = model.predict(
                items,
                prediction_length=HORIZON + 1,
                batch_size=batch,
                context_length=model.model_context_length,
                cross_learning=False,
                symmetric_averaging=False,
                trend_differencing=False,
                context_upsampling=False,
                nan_context_fallback=None,
            )
            z = torch.stack(prediction)[:, 0].transpose(1, 2).float().cpu().numpy()
            assert z.shape == (len(items), HORIZON + 1, len(levels))
            assert np.isfinite(z).all() and (z >= 0).all()
            raw[sl] = z[:, 1:]
            done = b + len(items)
            if not pilot and done % (batch * 64) == 0:
                tmp = path.with_suffix(".tmp.npz")
                np.savez(
                    tmp,
                    raw=raw[:done],
                    signature=signature,
                    batch=batch,
                    revision=snapshot("large").name,
                )
                tmp.replace(checkpoint)
            if b == first:
                n0, started = done, time.monotonic()
            elif done == len(ix) or b % (100 * batch) == 0 or b == batch * 8:
                rate = (done - n0) / (time.monotonic() - started)
                peak = torch.cuda.max_memory_reserved() / 1024**3
                print(
                    f"{done}/{len(ix)}, {rate:.1f} series/s, projected full {n_total / rate:.1f}s, peak reserved {peak:.2f} GiB",
                    flush=True,
                )
    if not pilot:
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            raw=raw.reshape(len(origins), len(roster), len(TARGETS), HORIZON, len(levels)),
            levels=levels,
            origins=dates[origins].to_numpy(),
            issues=(dates[origins] + pd.Timedelta(hours=16, minutes=30)).to_numpy(),
            # The last six issues have later leads beyond the last meter date.
            targets=dates[origins].to_numpy()[:, None]
            + np.arange(1, HORIZON + 1) * np.timedelta64(1, "D"),
            names=TARGETS,
            units=UNITS,
            signature=signature,
            batch=batch,
            revision=snapshot("large").name,
        )
        tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "forecast", "score"))
    p.add_argument("path", type=Path)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    if args.stage == "score":
        from daily_scores import score

        score(args.path)
    else:
        forecast(args.path, args.batch, args.stage == "pilot")
