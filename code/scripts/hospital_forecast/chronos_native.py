"""Replay a pinned Chronos checkpoint with every native quantile on the common test panel."""

import argparse
import fcntl
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from chronos_full_context import DIR, MAX_CONTEXT, load_model
from horizon_design import LEADS, at_lead


def replay(family, model, levels, test, arrays, mask, lead, context, batch_size):
    dest = DIR / "chronos3/native" / f"d{lead:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"{family}_c{context}.npz"
    origins = at_lead(test, arrays, lead)
    horizon = int((origins["first"] + origins.n - origins["last"] - 1).max())
    keys = origins.loc[mask]
    rows = keys.index.to_numpy()
    if target.exists():
        with np.load(target) as a:
            np.testing.assert_array_equal(a["row"], rows)
            np.testing.assert_array_equal(a["levels"], levels)
        return
    last = keys["last"].to_numpy()
    sites = keys.j.to_numpy()
    target_steps = (keys["first"].to_numpy() - last - 1)[:, None] + np.minimum(
        np.arange(50), keys.n.to_numpy()[:, None] - 1
    )
    assert last.min() + 1 >= context and target_steps.max() < horizon
    block_size = batch_size * 16
    partial = dest / (target.stem + "_chunks")
    partial.mkdir(exist_ok=True)
    parts = []
    for start in range(0, len(keys), block_size):
        sl = slice(start, min(start + block_size, len(keys)))
        path = partial / f"{start:05d}.npz"
        parts.append(path)
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(
                    saved["row"],
                    rows[sl],
                    err_msg="Use the original batch size to resume these forecast chunks",
                )
                if saved["raw"].shape != (sl.stop - sl.start, 50, len(levels)):
                    raise ValueError(f"Unexpected forecast dimensions in {path}")
            continue
        out = []
        for i in range(sl.start, sl.stop, batch_size):
            batch = slice(i, min(i + batch_size, sl.stop))
            history = arrays["hist"][
                last[batch, None] + np.arange(1 - context, 1), sites[batch, None]
            ]
            options = dict(
                prediction_length=horizon,
                quantile_levels=levels,
                batch_size=batch_size,
                cross_learning=False,
            )
            if family != "chronos2":
                options["context_length"] = context
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=family == "chronos2"),
            ):
                q, _ = model.predict_quantiles(torch.from_numpy(history[:, None, :]), **options)
            values = torch.stack([x[0] for x in q]).float().cpu().numpy()
            assert values.shape == (len(history), horizon, len(levels))
            out.append(np.take_along_axis(values, target_steps[batch, :, None], axis=1))
        raw = np.concatenate(out)
        assert np.isfinite(raw).all()
        with NamedTemporaryFile(dir=partial, delete=False) as tmp:
            np.savez(tmp, row=rows[sl], raw=raw)
        Path(tmp.name).replace(path)
        print(f"{family} {context} D{lead}: {sl.stop}/{len(rows)}", flush=True)
    grids, ids = [], []
    for path in parts:
        with np.load(path) as a:
            ids.append(a["row"])
            grids.append(a["raw"])
    np.testing.assert_array_equal(np.concatenate(ids), rows)
    raw = np.concatenate(grids)
    assert raw.shape == (len(rows), 50, len(levels))
    with NamedTemporaryFile(dir=dest, delete=False) as tmp:
        np.savez(
            tmp,
            row=rows,
            levels=levels,
            raw_forecast=raw,
            forecast=np.maximum(0, np.sort(raw, axis=-1)),
        )
    Path(tmp.name).replace(target)
    for path in parts:
        path.unlink()
    partial.rmdir()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=MAX_CONTEXT, required=True)
    p.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    p.add_argument("--contexts", type=int, nargs="+")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    test = pd.read_parquet(DIR / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(DIR / "panel.npz") as a:
        arrays = {k: a[k] for k in ("utc", "hist", "y")}
    mask = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, h).eligible for h in LEADS]
    )
    model = load_model(args.family)
    levels = list(model.quantiles)
    assert np.all(np.diff(levels) > 0) and 0.5 in levels
    for ctx in args.contexts or [MAX_CONTEXT[args.family], 672]:
        assert ctx in (672, MAX_CONTEXT[args.family])
        for lead in args.leads:
            directory = DIR / "chronos3/native" / f"d{lead:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f".{args.family}_c{ctx}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                replay(args.family, model, levels, test, arrays, mask, lead, ctx, args.batch_size)
