"""Sample-size stress test. Stream larger PathFM samples in memory, retain only scores."""

import os
import sys
import time

import fresh
import numpy as np
import pandas as pd
from combine_paths import assign, crps, exact, extra, primary, report, smooth, weights
from joint_public import ROOT, PathFMPipeline, torch
from scipy.ndimage import gaussian_filter1d
from streams import V2, hospital, public, quantiles


def compute(x, y, q, M, clip=False):
    h = y.shape[1]
    obs = primary(y)
    unseen = extra(y)
    outputs = {}

    def add(name, a):
        if clip:
            a = a.clip(min=0)
        v = primary(a)
        score = crps(v, obs)
        more = crps(extra(a), unseen)
        outputs[name] = dict(
            combined=score @ weights(h),
            step=score[:, :h].mean(-1),
            sum=score[:, h],
            peak=score[:, h + 1],
            ramp=more[:, 2],
            peak_time=more[:, 4],
            two_period_peak=more[:, 3],
        )

    add("PathFM", x)
    u = assign(x, q[:, :, :h])
    add("Ranks", u)
    if os.environ.get("EXTENDED") == "1":
        for penalty in [1.0, 4.0, 16.0]:
            add(f"Exact {int(penalty)}", exact(x, q[:, :, :h], penalty))
        add("Shift", x + (u - x).mean(axis=1, keepdims=True))
    add("Smooth", smooth(x, q, M, 4.0))
    add("Gaussian", x + gaussian_filter1d(u - x, 1.5, axis=-1))
    add("Filtered ranks", assign(x + gaussian_filter1d(u - x, 1.5, axis=-1), q[:, :, :h]))
    # Randomly split and exchange values at identical ranks. This preserves
    # every quantile at every step exactly and changes only the paths.
    n = x.shape[1]
    rng = np.random.default_rng(411)
    vals = []
    for i in range(6):
        w = x[:, rng.permutation(n)]
        a, b = np.split(w, 2, axis=1)
        swapped = np.concatenate(
            [assign(a, np.sort(b, axis=1)), assign(b, np.sort(a, axis=1))], axis=1
        )
        np.testing.assert_array_equal(np.sort(swapped, axis=1), np.sort(x, axis=1))
        add("Swapped", swapped)
        vals.append(outputs["Swapped"])
    outputs["Swapped"] = {k: np.mean([v[k] for v in vals], 0) for k in vals[0]}
    return outputs


def sources(which):
    if which == "Public":
        for g, (name, ctx, *_) in zip(public(), fresh.batches(), strict=True):
            assert name == g["name"]
            sel = np.linspace(0, len(ctx) - 1, min(len(ctx), 64)).round().astype(int)
            yield g, sel, ctx[sel], np.abs(ctx[sel, : -16 * g["y"].shape[1]]).mean(1)
    else:
        with np.load(V2 / "panel.npz") as data:
            hist = data["hist"]
            dates = pd.DatetimeIndex(data["day"][::48])
            truth = data["y"]
        roster = pd.read_csv(V2 / "roster.csv").set_index("j")
        for g in hospital():
            j = g["name"]
            sel = g["subset"][::2]
            first = 48 * dates.get_indexer(
                pd.Timestamp("2025-06-01") + pd.to_timedelta(g["dates"][sel], unit="D")
            )
            sc = np.full(len(sel), roster.loc[j, "scale_kwh"])
            np.testing.assert_allclose(
                truth[first[:, None] + np.arange(48), j] / sc[:, None], g["y"][sel]
            )
            ctx = hist[first[:, None] - 16 + np.arange(-1343, 1), j]
            assert np.isfinite(ctx).all()
            yield g, sel, ctx, sc


@torch.inference_mode()
def run(which):
    torch.manual_seed(42)
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    n = 64
    net = PathFMPipeline.from_pretrained(
        str(ROOT / "model"),
        device="cpu",
        num_samples=n,
        seed=42,
        steps=1,
        sampler_method="parallel",
        source_sampling="stratified",
        local_files_only=True,
    )
    off = 15 if which == "SENSE" else 0
    start = time.monotonic()
    stream = 80000
    data = []
    for i, (g, sel, ctx, sc) in enumerate(sources(which)):
        m = g["y"].shape[-1]
        rows = []
        for k in range(0, len(ctx), 12):
            net.set_stream(stream)
            a = torch.from_numpy(ctx[k : k + 12, None].astype("f"))
            out = (
                torch.stack(net.predict_samples(a, prediction_length=m + off))[:, 0, :, off:]
                .float()
                .numpy()
            )
            rows.append(out)
            stream += len(a)
        x = np.concatenate(rows) / sc[:, None, None]
        extended = os.environ.get("EXTENDED") == "1"
        metrics = compute(
            x, g["y"][sel], quantiles(g["q"][sel], n), g["M"], clip=which == "SENSE" and extended
        )
        data.append(
            dict(
                metrics=metrics,
                source=which + ("_extended" if extended else "_64"),
                group=g["group"],
                dates=g["dates"][sel],
                draws=n,
                name=g["name"],
            )
        )
        if i % 5 == 0:
            print(which, i, stream - 80000, round(time.monotonic() - start, 1), flush=True)
    report(data)


if __name__ == "__main__":
    run(sys.argv[1])
