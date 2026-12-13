"""Replay every native output knot of the two frozen rivals at their longest usable context.

The released Forecast objects from both packages contain quantile levels and a
quantile tensor. Save the original predictions and the study's nonnegative
meter forecasts, checking the thirteen previously archived levels independently.
"""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from foundation_rival_endpoints import DEST, LABEL, STUDY, target_steps
from horizon_design import LEADS, at_lead, path_for


def save(path, rows, levels, raw):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        np.savez(f, row=rows, levels=levels, raw_forecast=raw, forecast=np.maximum(raw, 0))
    Path(f.name).replace(path)


def native(family, model, arrays, test, use, lead, batch_size, short=False):
    from foundation import LEVELS, run_batches

    label = "c672" if short else LABEL[family]
    if short:
        rows = np.flatnonzero(use)
        old = np.load(path_for(STUDY, family + "_load", lead), mmap_mode="r")[rows]
    else:
        with np.load(DEST / f"d{lead:02d}" / f"{family}_{label}.npz") as a:
            old = a["forecast"]
            rows = a["row"]
    keys = at_lead(test, arrays, lead)
    horizon = int((keys["first"] + keys.n - keys["last"] - 1).max())
    keys = keys.loc[use]
    np.testing.assert_array_equal(rows, keys.index)
    levels = list(model.quantile_levels if family == "timestral" else model.config.quantile_levels)
    overlap = [levels.index(v) for v in LEVELS]
    assert len(levels) == 21 and np.all(np.diff(levels) > 0)
    widths = (
        keys["last"].to_numpy() + 1 - np.isfinite(arrays["y"]).argmax(axis=0)[keys.j.to_numpy()]
    )
    if short:
        widths[:] = 672
    elif family == "timestral":
        assert widths.min() >= model.max_context
        widths[:] = model.max_context
    steps = target_steps(keys)
    target = DEST / f"d{lead:02d}" / f"{family}_{label}_native.npz"
    partial = target.with_suffix(".partial")
    if target.exists():
        with np.load(target) as s:
            np.testing.assert_array_equal(s["row"], rows)
            np.testing.assert_array_equal(s["levels"], levels)
            if family == "timestral" and not short:
                np.testing.assert_array_equal(s["forecast"][:, :, overlap], old)
        return
    ready = np.zeros(len(rows), dtype=bool)
    raw = np.empty((len(rows), 50, len(levels)), dtype=np.float32)
    if partial.exists():
        with np.load(partial) as s:
            ix = pd.Index(rows).get_indexer(s["row"])
            assert (ix >= 0).all() and len(np.unique(ix)) == len(ix)
            np.testing.assert_array_equal(s["levels"], levels)
            raw[ix], ready[ix] = s["raw_forecast"], True
    count = int(ready.sum())
    # Keep batch sizes, original ordering and variable-width buckets identical to the archived run.
    for width, ids in pd.Series(widths).groupby(widths, sort=True).groups.items():
        group = ids.to_numpy()
        for offset in range(0, len(group), 128):
            batch = group[offset : offset + 128]
            if ready[batch].all():
                continue
            k = keys.iloc[batch]
            x = arrays["hist"][
                k["last"].to_numpy()[:, None] + np.arange(1 - width, 1), k.j.to_numpy()[:, None]
            ]
            q, _ = run_batches(family, model, x, horizon, None, levels, batch_size, "cuda:0")
            values = np.take_along_axis(q, steps[batch, :, None], axis=1)
            assert np.isfinite(values).all() and (np.diff(values, axis=-1) >= 0).all()
            if family == "timestral" and not short:
                np.testing.assert_array_equal(np.maximum(values[:, :, overlap], 0), old[batch])
            raw[batch], ready[batch] = values, True
            if ready.sum() - count >= 256:
                save(partial, rows[ready], levels, raw[ready])
                count = int(ready.sum())
                print(
                    f"{family} D{lead} all {len(levels)} native knots: {count}/{len(rows)}",
                    flush=True,
                )
    assert ready.all()
    save(partial, rows, levels, raw)
    partial.replace(target)
    print(
        f"Saved {target.name}, maximum original-grid difference "
        f"{np.max(abs(np.maximum(raw[:, :, overlap], 0) - old)):.4g} kWh",
        flush=True,
    )


if __name__ == "__main__":
    import torch
    from foundation import load_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=LABEL, required=True)
    p.add_argument("--leads", nargs="+", type=int, choices=LEADS, default=LEADS)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--short-control", action="store_true")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(2)
    model = load_model(args.family, "cuda:0")
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(STUDY / "panel.npz") as a:
        arrays = {key: a[key] for key in ("utc", "y", "hist")}
    use = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, h).eligible for h in LEADS]
    )
    for h in args.leads:
        native(args.family, model, arrays, test, use, h, args.batch_size, args.short_control)
