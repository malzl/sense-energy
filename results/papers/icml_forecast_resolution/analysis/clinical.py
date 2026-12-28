"""Full-period comparison. Run locally. No clinical observations or site-level results saved."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import numpy as np
import pandas as pd
import torch
from combine_paths import assign
from operations import evaluate, results, revisions
from streams import LEVELS, Q13, V2, hospital, quantiles


def compare(g, x, include_bands=False):
    subset = np.ones(len(x), bool)
    subset[g["subset"]] = False
    paths = {"native": x}
    for key, q, lv in [
        ("base", g["q"][:, :48].clip(min=0), LEVELS),
        ("cap", g["q"][:, :48, 3:-3].clip(min=0), LEVELS[3:-3]),
        ("weather", g["mixed"], Q13),
    ]:
        models = revisions(x, q, lv, extras=key != "cap")
        for k, m in models.items():
            paths[key + "_" + k] = m
        if include_bands:
            from bands import forecasts

            more = forecasts(x, q, lv, extended=key != "cap")
            for name in ["band", "envelope", "fixed_envelope", "interval_envelope", "project"]:
                if name in more:
                    paths[key + "_alt_" + name] = more[name]
            np.testing.assert_array_equal(more["interval"], models["interval"])
        # The reference drawn from previous probability-scale errors uses 28 previous days.
        u = g["pit"][:, :, :48] if key != "weather" else g["w_pit"]
        assert u.shape == (len(x), 28, 48)
        u = u + np.random.default_rng(413).uniform(-1e-8, 1.0e-8, size=u.shape)
        paths[key + "_history28"] = assign(u, quantiles(q, 28, lv))
    a = results("", g["group"], paths, g["y"], g["dates"])
    b = dict(
        n=subset.sum(),
        name="",
        family=g["group"],
        dates=g["dates"][subset],
        metrics={k: {m: s[subset] for m, s in score.items()} for k, score in a["metrics"].items()},
    )
    return a, b


def main():
    extra = "--bands" in sys.argv
    root = Path(os.environ.get("PATHFM_ROOT", "/tmp/paths-XcKXbusG"))
    sys.path.insert(0, str(root / "PathFM/src"))
    from pathfm import PathFMPipeline

    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.15, 0)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = PathFMPipeline.from_pretrained(
        str(root / "model"),
        device="cuda:0",
        num_samples=32,
        seed=42,
        steps=1,
        sampler_method="parallel",
        source_sampling="stratified",
        local_files_only=True,
    )
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    with np.load(V2 / "panel.npz") as data:
        hist = data["hist"]
        labels = pd.DatetimeIndex(data["day"][::48])
        truth = data["y"]
    jobs = []
    start = time.monotonic()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=5) as pool:
        for i, g in enumerate(hospital()):
            j = g["name"]
            index = labels.get_indexer(
                pd.Timestamp("2025-06-01") + pd.to_timedelta(g["dates"], unit="D")
            )
            assert np.all(index >= 0)
            first = 48 * index
            scale = roster.loc[j, "scale_kwh"]
            np.testing.assert_allclose(truth[first[:, None] + np.arange(48), j] / scale, g["y"])
            ctx = hist[first[:, None] - 16 + np.arange(-1343, 1), j]
            assert np.isfinite(ctx).all()
            out = []
            for pos in range(0, len(ctx), 24):
                model.set_stream(415000 + i * 1000 + pos)
                z = torch.tensor(ctx[pos : pos + 24, None], dtype=torch.float32)
                x = (
                    torch.stack(model.predict_samples(z, prediction_length=63))[:, 0, :, 15:]
                    .float()
                    .cpu()
                    .numpy()
                )
                out.append(x)
            x = np.concatenate(out).astype(float) / scale
            assert np.isfinite(x).all() and x.shape == (len(ctx), 32, 48)
            jobs.append(pool.submit(compare, g, x.clip(min=0), extra))
            if i >= 6:
                jobs[i - 6].result()
            if i % 10 == 0:
                print("completed", i + 1, round(time.monotonic() - start), flush=True)
    full, remainder = zip(*(j.result() for j in jobs))
    assert len(full) == 77 and sum(g["n"] for g in full) == 21240
    refs = [
        "native",
        "base_rank",
        "base_ecc",
        "base_pairs",
        "base_smooth",
        "base_column",
        "base_history28",
        "cap_rank",
        "cap_ecc",
        "weather_rank",
        "weather_ecc",
        "weather_smooth",
        "weather_history28",
        "weather_pairs",
    ]
    if extra:
        refs += ["base_interval", "weather_interval", "base_relax", "weather_relax"]
    tag = "clinical_bands" if extra else "clinical"
    evaluate.report(full, refs, tag)
    evaluate.report(remainder, refs, tag + "_extra", details=False)


if __name__ == "__main__":
    main()
