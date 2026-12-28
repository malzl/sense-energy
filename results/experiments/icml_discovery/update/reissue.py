"""Intraday Chronos-3 Large reissue. Freeze all weather information at the original issue."""

import os, time, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
import foundation as base

origins = [4, 8, 12, 16, 20]
probs = ((np.arange(25) + 0.5) / 25).tolist()


def instances(part):
    date = pd.Timestamp("2025-06-01" if part == "test" else "2024-06-01")
    src = "test" if part == "test" else "confirm"
    info = ROOT / "results/experiments/icml_spans/local/nhs" / part
    ix = pd.read_csv(info / "index.csv")
    c = base.case_frame(src, 1)
    w = np.load(base.OUT / "inputs" / f"temperature_{src}_d01.npz")
    assert np.array_equal(c.j.values, w["j"])
    pr, fut = w["past"], w["future"]
    c["slotday"] = (c.day - date).dt.days
    ci = pd.MultiIndex.from_frame(c[["j", "slotday"]]).get_indexer(
        pd.MultiIndex.from_frame(ix[["j", "day"]])
    )
    assert min(ci) >= 0 and w["complete"][ci].all()
    sel = c.iloc[ci]
    a = np.load(base.OUT / "panel.npz")
    x, y, hol = a["hist"], a["y"], a["holiday"]
    start = np.argmax(np.isfinite(y), axis=0)
    dates = pd.DatetimeIndex(a["day"][::48])
    daily = y.reshape(-1, 48, y.shape[1]).transpose(0, 2, 1)
    mask = (
        np.isfinite(daily).all(-1)
        & ((dates < date) & ~a["clock_change"][::48].astype(bool))[:, None]
    )
    scale = np.array([daily[mask[:, j], j].astype(float).mean() for j in range(len(start))])
    j = ix.j.to_numpy()
    first = sel["first"].to_numpy()
    last = sel["last"].to_numpy()
    assert np.allclose(
        daily[first // 48, j] / scale[j, None], np.load(info / "y.npy"), rtol=1.0e-5, atol=1.0e-6
    )
    assert np.allclose(daily[first // 48, j], x[first[:, None] + np.arange(48), j[:, None]])

    def item(num, ctx):
        case, slot = divmod(num, 5)
        site = j[case]
        cut = first[case] + 2 * origins[slot]
        begin = max(start[site], cut - ctx)
        split = last[case] + 1
        ns = cut - split
        assert begin < split < cut and ns + 8 <= fut.shape[1]
        temp = np.concatenate([pr[begin:split, site], fut[ci[case], :ns]]).astype("float32")
        return dict(
            target=x[begin:cut, site].astype("float32"),
            past_covariates=dict(holiday=hol[begin:cut].astype("float32"), temperature=temp),
            future_covariates=dict(
                holiday=hol[cut : cut + 8].astype("float32"),
                temperature=fut[ci[case], ns : ns + 8].astype("float32"),
            ),
        )

    return len(ix) * 5, item, np.repeat(scale[j], 5)


if __name__ == "__main__":
    part, context, batch, start, step = sys.argv[1:6]
    context, batch, start, step = map(int, [context, batch, start, step])
    deadline = float(os.environ["GPU_STOP"])
    n, item, scales = instances(part)
    print("verified", n, part, context)
    if os.environ.get("CPU_CHECK"):
        sys.exit()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Only physical GPU 1 is allocated to this experiment.")
    assert time.time() < deadline
    import torch

    torch.set_num_threads(3)
    path = Path(os.environ["RUN_CACHE"]) / f"large_{part}_{context}"
    path.mkdir(exist_ok=True)
    family = "large"
    model = base.load(family)
    chunk = 256
    tic = time.monotonic()
    count = 0
    for lo in np.random.default_rng(413).permutation(list(range(start * chunk, n, chunk * step))):
        fn = path / f"{lo:06d}.npy"
        if fn.exists():
            continue
        hi = min(n, lo + chunk)
        parts = []
        for i in range(lo, hi, batch):
            if time.time() > deadline - 120:
                sys.exit(1)
            items = [item(k, context) for k in range(i, min(i + batch, hi))]
            with torch.inference_mode():
                out, _ = model.predict_quantiles(
                    items,
                    prediction_length=8,
                    quantile_levels=probs,
                    batch_size=batch,
                    cross_learning=False,
                    context_length=context,
                    symmetric_averaging=False,
                    trend_differencing=False,
                    context_upsampling=False,
                )
            parts.extend([v[0].float().cpu().numpy()[[1, 3, 7]] for v in out])
            if count == 0 and i == lo:
                print(
                    "Initial batch", time.monotonic() - tic, torch.cuda.max_memory_allocated() / 1e9
                )
        q = np.stack(parts) / scales[lo:hi, None, None]
        assert q.shape == (hi - lo, 3, len(probs)) and np.isfinite(q).all()
        tmp = fn.with_suffix(".tmp.npy")
        np.save(tmp, q.astype("float32"))
        tmp.replace(fn)
        count += hi - lo
        print(f"{part} {context} {count} / {n} cumulative {count / (time.monotonic() - tic):.2f}/s")
