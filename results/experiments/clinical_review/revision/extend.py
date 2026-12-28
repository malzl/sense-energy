"""Run both native heads on the rest of the clinical panel. Two disjoint shards."""

import os
import sys
import time

import numpy as np
import pandas as pd
from native import HERE, V2, inputs_for, load, panel

CACHE = HERE / "private"


def partition():
    _, test, sub = panel()
    acute = pd.read_csv(V2 / "roster.csv").query("acute").j
    warm = test.index[
        ~test.clock_change & test.observed.eq(48) & ~test.validpeak & test.j.isin(acute)
    ]
    other = test.index[~test.clock_change & test.observed.eq(48) & ~test.j.isin(acute)]
    return test, sub, warm, other


def run(part):
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(3)
    test, _, warm, other = partition()
    with np.load(V2 / "panel.npz") as z:
        a = {k: z[k] for k in ("hist", "holiday", "y")}
    first = np.isfinite(a["y"]).argmax(0)
    with np.load(V2 / "inputs/temperature_test_d01.npz") as z:
        temp = {k: z[k] for k in ("past", "future")}
    model = load("large")
    levels = list(model.quantiles)
    opts = dict(
        prediction_length=63,
        quantile_levels=levels,
        batch_size=48,
        context_length=32768,
        cross_learning=False,
        symmetric_averaging=False,
        trend_differencing=False,
        context_upsampling=False,
    )

    def array(pred):
        return np.stack([x[0].float().cpu().numpy() for x in pred])

    # The same forward call returns unaggregated quantiles. Reapply the public
    # wrapper's clipping and rounding, and verify against predict_quantiles.
    def collect(module, args, kwargs, out):
        x = kwargs["context"][::3].nan_to_num(nan=0.0)
        q = out.quantile_preds[::3].to(x).transpose(-1, -2)[:, 15:63].clone()
        assert (kwargs["group_ids"].diff() != 0).sum().item() == len(x) - 1
        nonneg = (x >= 0).all(-1)
        integer = (x == x.round()).all(-1)
        q[nonneg] = q[nonneg].clamp(min=0)
        q[integer] = q[integer].round()
        assert (x.abs().sum(-1) > 0).all()
        collected.append(q.float().cpu().numpy())

    out = CACHE / "clinical"
    out.mkdir(exist_ok=True)
    t0 = time.monotonic()
    n = 0
    for name, ids in [("warmup", warm), ("other", other)]:
        for i in range(96 * part, len(ids), 192):
            dest = out / f"{name}-{i:05d}.npz"
            ix = ids[i : i + 96].to_numpy()
            if dest.exists():
                with np.load(dest) as z:
                    np.testing.assert_array_equal(z["ids"], ix)
                continue
            items = [
                inputs_for(("large", 32768, "temp"), test, a, first, temp, j, j + 1)[0] for j in ix
            ]
            collected = []
            hook = model.model.register_forward_hook(collect, with_kwargs=True)
            with torch.inference_mode():
                pk = array(
                    model.predict_quantiles(
                        items, aggregation="max", aggregation_indices=list(range(15, 63)), **opts
                    )[0]
                )[:, 0]
                hook.remove()
                q = np.concatenate(collected)
                assert q.shape == (len(ix), 48, len(levels)) and pk.shape == (len(ix), len(levels))
                if i < 192 or i + 192 >= len(ids):
                    single = array(model.predict_quantiles(items, **opts)[0])[:, 15:63]
                    np.testing.assert_array_equal(q, single)
                    print("Verified both heads", name, i)
                assert np.isfinite(q).all() and np.isfinite(pk).all()
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, ids=ix, levels=levels, q=q, pk=pk)
            tmp.replace(dest)
            n += len(ix)
            print(
                name, part, i + len(ix), len(ids), round(n / (time.monotonic() - t0), 2), "cases/s"
            )


def combine(warm_only=False):
    test, sub, warm, other = partition()
    complete = test.index[~test.clock_change & test.observed.eq(48)]
    for name, ix in [("warmup", warm), ("other", other)]:
        if name == "other" and warm_only:
            return
        chunks = []
        peaks = []
        for i in range(0, len(ix), 96):
            with np.load(CACHE / "clinical" / f"{name}-{i:05d}.npz") as z:
                np.testing.assert_array_equal(ix[i : i + 96], z["ids"])
                if not i:
                    levels = z["levels"]
                np.testing.assert_array_equal(levels, z["levels"])
                chunks.append(z["q"])
                peaks.append(z["pk"])
        if name == "warmup":
            np.savez(
                CACHE / "warmup.npz",
                ids=warm,
                levels=levels,
                q=np.maximum(0, np.sort(np.concatenate(chunks), axis=-1)),
            )
        else:
            with (
                np.load(CACHE / "slots.npz") as z,
                np.load(CACHE / "max.npz") as m,
                np.load(CACHE / "warmup.npz") as b,
            ):
                np.testing.assert_array_equal(z["levels"], levels)
                np.testing.assert_array_equal(z["ids"], m["ids"])
                ids = pd.Index(np.concatenate([ix, z["ids"], warm]))
                assert ids.is_unique and not len(complete.difference(ids))
                q = np.concatenate([*chunks, z["q"], b["q"]])[ids.get_indexer(complete)]
                np.savez(
                    CACHE / "clinical_slots.npz",
                    ids=complete,
                    levels=levels,
                    q=np.maximum(0, np.sort(q, axis=-1)),
                )
                ids = pd.Index(np.concatenate([ix, m["ids"]]))
                assert ids.is_unique and not len(sub.index.difference(ids))
                pk = np.concatenate([*peaks, m["q"]])[ids.get_indexer(sub.index)]
                np.savez(
                    CACHE / "clinical_max.npz",
                    ids=sub.index,
                    levels=levels,
                    q=np.maximum(0, np.sort(pk, axis=-1)),
                )


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg in ("0", "1"):
        run(int(arg))
    else:
        assert arg in ("warmup", "combine")
        combine(arg == "warmup")
