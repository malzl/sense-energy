"""Offline, CPU-only PathFM comparison on sampled development dates.

Point PATHFM_ROOT to a directory containing PathFM/src and model. The checked
source revision is 8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b.
No predictions or individual scores are written.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from experiments import SOURCES, boot, panel, valid
from headroom import TARGETS, base
from transport import scores

WEIGHTS = "69ad3b4b9ed31677e09b54c5acde2a1fb3e6c2e4021ecd4fd6f36905970c01d2"
N = 28


def load(root=None, threads=5):
    """Load the local general-purpose 125M checkpoint for CPU prediction."""
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    root = Path(root or os.environ["PATHFM_ROOT"])
    with (root / "model/model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Unexpected PathFM checkpoint")
    sys.path.insert(0, str(root / "PathFM/src"))
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from pathfm import PathFMPipeline

    return PathFMPipeline.from_pretrained(
        str(root / "model"),
        device="cpu",
        num_samples=N,
        steps=1,
        seed=42,
        sampler_method="parallel",
        source_sampling="stratified",
        local_files_only=True,
    )


def contexts(y, idx):
    """Causally fill history and end the 28-day window at the issue slot."""
    h = y.shape[1]
    assert h in (24, 48)
    gap = 15 if h == 48 else 8
    s = pd.Series(y.reshape(-1))
    hist = s.ffill(limit=2).fillna(s.shift(7 * h)).ffill().fillna(0.0).to_numpy("float32")
    index = np.asarray(idx)[:, None] * h - gap + np.arange(-28 * h, 0)
    assert (index >= 0).all()
    return hist[index]


def predict(model, context, stream, batch=20):
    """Predict 28 univariate paths per issue in the input scale, with no clipping."""
    import torch

    h = context.shape[1] // 28
    assert h in (24, 48) and context.shape[1] == 28 * h and np.isfinite(context).all()
    gap = 15 if h == 48 else 8
    out = []
    with torch.inference_mode():
        model.set_stream(stream)
        for pos in range(0, len(context), batch):
            x = torch.as_tensor(context[pos : pos + batch, None], dtype=torch.float32)
            paths = torch.stack(model.predict_samples(x, prediction_length=h + gap))
            out.append(paths[:, 0, :, gap:].numpy())
    z = np.concatenate(out)
    assert z.shape == (len(context), N, h) and np.isfinite(z).all()
    return z


def sample(source):
    """Use the same 28 calendar dates for all available sites in each source."""
    dates, data, groups, active, first = panel(source, final=False)
    _, start, _ = SOURCES[source]
    assert dates.max().date() <= date.fromisoformat(start) - timedelta(days=2)
    if source == "sense":
        assert data.shape[1] == 55 and len(np.unique(groups)) == 14
    h = data.shape[-1]
    eligible = np.vstack([valid(y, active) for y in data.transpose(1, 0, 2)])
    days = np.flatnonzero((dates >= first) & eligible.any(0))
    late = days[days >= days.min() + 220]
    chosen = late[np.linspace(0, len(late) - 1, 28).round().astype(int)]
    assert len(np.unique(chosen)) == 28
    rows = []
    for j, y in enumerate(data.transpose(1, 0, 2)):
        idx, ii, t, fc = base(dates, y, active, first)
        mask = np.isin(idx, chosen)
        idx, ii = idx[mask], ii[mask, :N]
        if len(idx) == 0:
            continue
        d = dict(y=t[idx, :h], yy=t[idx, h:])
        hist = t[ii, :h]
        d["history"] = hist
        d["residual"] = fc[idx, None, :h] + (hist - fc[ii, :h])
        d["direct"] = fc[idx, None, h:] + (t[ii, h:] - fc[ii, h:])
        d["context"] = contexts(t[:, :h], idx)
        d["day"] = idx
        d["j"] = np.full(len(idx), j)
        rows.append(d)
    x = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    x["group"] = groups[x["j"]]
    return x


def summary(source, x):
    names = ["native", "residual", "direct", "history"]
    metrics = [*TARGETS, "slot"]
    v = np.stack([scores(x[k].clip(min=0), x, k == "direct") for k in names], axis=1)
    j = pd.factorize(x["j"])[0]
    sites, b = boot(v.reshape(len(v), -1), x["day"], j, x["group"], draws=1500)
    sites = sites.reshape(-1, len(names), len(metrics))
    b = b.reshape(-1, len(names), len(metrics))
    avg = sites.mean(0)
    print(
        source,
        len(v),
        "cases",
        len(sites),
        "series",
        len(np.unique(x["group"])),
        "groups",
        flush=True,
    )
    print(pd.DataFrame(100 * avg, index=names, columns=metrics).round(4).to_string(), flush=True)
    out = []
    for r in range(1, len(names)):
        for i, k in enumerate(metrics):
            if k == "slot" and names[r] == "direct":
                continue
            gain = 100 * (1 - avg[0, i] / avg[r, i])
            low, high = np.percentile(100 * (1 - b[:, 0, i] / b[:, r, i]), [2.5, 97.5])
            out.append(
                dict(
                    reference=names[r],
                    metric=k,
                    gain=gain,
                    low=low,
                    high=high,
                    wins=(sites[:, 0, i] < sites[:, r, i]).sum(),
                )
            )
    print(pd.DataFrame(out).round(3).to_string(index=False), flush=True)


def pilot():
    start = time.monotonic()
    model = load()
    for i, source in enumerate(SOURCES):
        x = sample(source)
        print(
            source,
            len(x["day"]),
            "sampled cases",
            round(time.monotonic() - start),
            "seconds",
            flush=True,
        )
        x["native"] = predict(model, x["context"], stream=2700 + i)
        summary(source, x)
        print(round(time.monotonic() - start), "seconds", flush=True)


if __name__ == "__main__":
    pilot()
