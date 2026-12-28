"""Chronos-3 native max and full half-hourly quantile replay on the existing acute panel."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "direct"))
from common_direct import V2, panel  # noqa: E402
from foundation import inputs_for, load  # noqa: E402


def run(kind, batch):
    import torch

    torch.set_num_threads(3)
    os.environ["HF_HUB_OFFLINE"] = "1"
    _, test, sub = panel()
    acute = pd.read_csv(V2 / "roster.csv").query("acute").j
    ids = sub.index[sub.j.isin(acute)].to_numpy()
    assert len(ids) == 3043
    if kind.startswith("partial"):
        partial = test.index[~test.clock_change & test.observed.between(1, 47)]
        assert len(partial) == 1739
        ids = partial[int(kind[-1]) :: 2].to_numpy()
    with np.load(V2 / "panel.npz") as a:
        arrays = {k: a[k] for k in ("hist", "holiday", "y")}
    first = np.isfinite(arrays["y"]).argmax(0)
    with np.load(V2 / "inputs/temperature_test_d01.npz") as z:
        temp = {k: z[k] for k in ("past", "future")}
    out = HERE / "private" / kind
    out.mkdir(parents=True, exist_ok=True)
    model = load("large")
    levels = list(model.quantiles)
    assert len(levels) == 103 and levels[0] == 0.001 and levels[-1] == 0.999
    opts = dict(
        prediction_length=63,
        quantile_levels=levels,
        batch_size=batch,
        context_length=32768,
        cross_learning=False,
        symmetric_averaging=False,
        trend_differencing=False,
        context_upsampling=False,
    )
    if kind == "max":
        opts.update(aggregation="max", aggregation_indices=list(range(15, 63)))
    start = time.monotonic()
    n = 0
    pieces = []
    for lo in range(0, len(ids), 64):
        ix = ids[lo : lo + 64]
        target = out / f"{lo:05d}.npz"
        if not target.exists():
            items = [
                inputs_for(("large", 32768, "temp"), test, arrays, first, temp, i, i + 1)[0]
                for i in ix
            ]
            with torch.inference_mode():
                q, _ = model.predict_quantiles(items, **opts)
            raw = np.stack([x[0].float().cpu().numpy() for x in q])
            values = raw[:, 0] if kind == "max" else raw[:, 15:63]
            assert np.isfinite(values).all()
            tmp = target.with_suffix(".tmp.npz")
            np.savez(tmp, ids=ix, levels=levels, raw=values)
            tmp.replace(target)
            n += len(ix)
            print(
                kind,
                lo + len(ix),
                len(ids),
                round(n / (time.monotonic() - start), 3),
                "cases/s",
                flush=True,
            )
        with np.load(target) as f:
            np.testing.assert_array_equal(ix, f["ids"])
            np.testing.assert_array_equal(levels, f["levels"])
            pieces.append(f["raw"])
    tmp = out.parent / f"{kind}.tmp.npz"
    np.savez(tmp, ids=ids, levels=levels, q=np.maximum(0, np.sort(np.concatenate(pieces), axis=-1)))
    tmp.replace(out.parent / f"{kind}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["max", "slots", "partial0", "partial1"])
    p.add_argument("--batch", type=int, default=24)
    args = p.parse_args()
    run(args.kind, args.batch)
