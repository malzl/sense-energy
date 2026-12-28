"""Chronological neural load forecasts. No externally pretrained models."""

# ruff: noqa: E402, PD011
# Restrict numeric threads before import. Arrow list scalars expose values.
import os

for lib in ("OMP", "NUMEXPR", "OPENBLAS", "NUMBA", "MKL"):
    os.environ[lib + "_NUM_THREADS"] = "1"
os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.special import ndtri
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SPANS = BASE / "icml_spans"
PUBLIC = BASE / "icml_public"
sys.path.insert(0, str(HERE.parent / "dependence"))
from joint_pool import GRID, LOCAL, M, gather, ranks
from joint_pool import crps as crps

TASKS = ("electricity", "proenfo_gfc12", "proenfo_gfc17", "ercot_1H", "entsoe_1H", "proenfo_gfc14")
META = pd.read_csv(SPANS / "routes/coverage/tasks.csv").set_index("task")


def native(task):
    cfg = META.loc[task]
    assert cfg.frequency == "h" and cfg.horizon == 168 and cfg.targets == 1
    rev = json.loads((PUBLIC / "fev_tasks.json").read_text())["revision"]
    cache = Path(
        os.environ.get(
            "FEV_CACHE",
            Path.home()
            / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots"
            / rev,
        )
    )
    folder = task[:-3] + "/1H" if task.endswith("_1H") else task
    p = cache / folder / "train-00000-of-00001.parquet"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == cfg.source_sha256
    data = pq.read_table(p, columns=["id", "timestamp", "target"], use_threads=False)
    data = data.take(np.argsort([str(j) for j in data["id"].to_pylist()])).replace_schema_metadata()
    y = np.stack([r.values.to_numpy(False) for r in data["target"]]).astype(float)
    stamps = np.stack([r.values.to_numpy(False) for r in data["timestamp"]]).astype(
        "datetime64[ns]"
    )
    assert len(y) == cfg["items"] and np.nanmin(y) >= 0
    assert (stamps == stamps[:1]).all() and (np.diff(stamps) == np.timedelta64(1, "h")).all()
    # Check all published test values and cutoffs using the official splitter.
    import datasets
    import fev

    ds = datasets.Dataset(data)
    for cutoff in range(-168 * int(cfg.windows), 0, 168):
        past, future = fev.utils.past_future_split(ds, "timestamp", cutoff, 168, 1, None)
        label = np.stack([r.values.to_numpy(False) for r in future.data.table["target"]])
        last = np.array(
            [r[-1].as_py() for r in past.data.table["timestamp"]], dtype="datetime64[ns]"
        )
        np.testing.assert_array_equal(label, y[:, cutoff:][:, :168])
        np.testing.assert_array_equal(last + np.timedelta64(1, "h"), stamps[:, cutoff])
    start = y.shape[1] % 24
    return (
        y[:, start:].reshape(len(y), -1, 24),
        pd.DatetimeIndex(stamps[0, start::24]),
        int(cfg.windows),
    )


def frame(task):
    if task == "electricity":
        with np.load(PUBLIC / "electricity.npz") as data:
            y = data["y"].astype(float)
            assert (
                hashlib.sha256(y.astype("<f8").tobytes()).hexdigest()
                == json.loads((PUBLIC / "electricity.json").read_text())["y_sha256"]
            )
            ts = pd.DatetimeIndex(data["dates"])
            y = y.transpose(1, 0, 2)
        start = ts.get_loc("2014-01-01")
        calibration = ts.get_loc("2013-01-01")
        return y, ts, 1, 1, start, calibration, calibration - 42
    y, ts, w = native(task)
    start = y.shape[1] - 7 * w
    # Reserve 28 weeks for the neural model and 28 for prior errors, up to 52 for fitting dependence.
    calibration = max(56 * 7, start - 52 * 7)
    return y, ts, 7, 0, start, calibration, calibration - 28 * 7


def fill(y):
    # Histories only. Carry the corresponding slot of the preceding week across a missing day.
    a = y.copy()
    for i in np.unique(np.nonzero(~np.isfinite(a))[1]):
        if i < 7:
            continue
        a[:, i] = np.where(np.isfinite(a[:, i]), a[:, i], a[:, i - 7])
    return a


def features(y, ts, d, gap, j, q):
    # Origins q are day indices. All actual input indices precede q-gap.
    s = y.shape[-1]
    batch = np.arange(d)
    old = q[:, None, None] - 7 * np.arange(1, 5)[None, :, None] + batch
    assert (old.max((1, 2)) < q - gap).all() and old.min() >= 0
    past = y[j[:, None, None], old]
    v = past.reshape(len(q), 4, d * s)
    scale = v.mean((1, 2)).clip(1.0e-6)
    u = v / scale[:, None, None]
    baseline = u.mean(1)
    prev = y[j, q - gap - 1] / scale[:, None]
    lastmean = prev.mean(1)
    lagweek = y[j, q - gap - 8] / scale[:, None]
    a = [u[:, i] for i in range(4)]
    a.extend(
        (
            baseline,
            u.std(1),
            u.max(1) - u.min(1),
            baseline - np.roll(baseline, 1, axis=1),
            np.roll(baseline, -1, axis=1) - baseline,
            np.tile(prev, (1, d)),
        )
    )
    for z in (lastmean, prev[:, -1], prev[:, -1] - lagweek[:, -1], u[:, 0].mean(1), u[:, 0].std(1)):
        a.append(np.broadcast_to(z[:, None], baseline.shape))
    step = np.arange(d * s)
    angle = step * 2 * np.pi / s
    for p in (1, 2):
        a.extend(np.broadcast_to(z, baseline.shape) for z in (np.sin(p * angle), np.cos(p * angle)))
    a.append(np.broadcast_to(step / (d * s), baseline.shape))
    dow = (ts[q].dayofweek.to_numpy()[:, None] + step // s) % 7
    a.extend((dow >= 5, np.sin(dow * 2 * np.pi / 7), np.cos(dow * 2 * np.pi / 7)))
    X = np.stack(a, axis=-1).astype("float32")
    assert np.isfinite(X).all()
    return X, baseline.astype("float32"), scale


def pairs(y, q, d):
    valid = np.isfinite(y).all(2)
    good = np.ones((len(y), len(q)), dtype=bool)
    for k in range(d):
        good &= valid[:, q + k]
    j, i = np.nonzero(good)
    return j, q[i]


def model(y, history, ts, d, gap, stop):
    # Sample hourly labels with replacement from earlier complete windows.
    q = np.arange(max(29, stop - 2 * 365), stop - gap - d + 1)
    j, q = pairs(y, q, d)
    assert q.max() + d <= stop - gap
    sample = np.random.default_rng(413)
    use = sample.choice(len(j), size=min(6000, len(j)), replace=False)
    j, q = j[use], q[use]
    x, b, scale = features(history, ts, d, gap, j, q)
    z = y[j[:, None], q[:, None] + np.arange(d)].reshape(len(q), -1) / scale[:, None]
    target = torch.tensor((z - b).reshape(-1), dtype=torch.float32)
    inp = torch.tensor(x.reshape(-1, x.shape[-1]))
    mu = inp.mean(0)
    sd = inp.std(0).clamp_min(0.02)
    inp = ((inp - mu) / sd).clamp(-5, 5)
    tau = torch.tensor(GRID, dtype=torch.float32)
    base = torch.tensor(0.1 * ndtri(GRID), dtype=torch.float32)
    torch.manual_seed(413)
    net = nn.Sequential(
        nn.Linear(inp.shape[1], 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, M)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)
    for t in range(1200):
        if t == 1000:
            opt.param_groups[0]["lr"] = 0.001
        select = torch.randint(len(inp), (512,))
        error = target[select, None] - (base + net(inp[select]))
        loss = (tau * error - error.clamp_max(0.0)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()

    @torch.inference_mode()
    def predict(X, level, scale):
        a = ((torch.tensor(X) - mu) / sd).clamp(-5, 5)
        z = net(a) + base + torch.tensor(level)[:, :, None]
        return np.maximum(0.0, np.sort(z.numpy().astype(float), axis=-1)) * scale[:, None, None]

    return predict, len(inp), q.max() + d - 1


def panels(task):
    y, ts, d, gap, start, first, stop = frame(task)
    filled = fill(y)
    assert (np.diff(ts.to_numpy()) == np.timedelta64(1, "D")).all()
    predict, labels, last = model(y, filled, ts, d, gap, stop)
    assert last <= stop - gap - 1
    print(task, "neural model fitted", labels, "last input date", ts[last], flush=True)
    j, q = pairs(y, np.arange(stop, y.shape[1] - d + 1), d)
    prior = []
    scales = []
    for i in range(0, len(q), 256):
        sl = slice(i, i + 256)
        x, b, scale = features(filled, ts, d, gap, j[sl], q[sl])
        prior.append(predict(x, b, scale))
        scales.append(scale)
    forecast = np.concatenate(prior)
    s = np.concatenate(scales)
    truth = y[j[:, None], q[:, None] + np.arange(d)].reshape(len(q), -1)
    e = (truth - np.median(forecast, axis=-1)) / np.maximum(
        forecast[:, :, 24] - forecast[:, :, 3], 0.01 * s[:, None]
    )
    assert np.isfinite(e).all()
    data = []
    for train in (True, False):
        rows = np.flatnonzero(
            (q >= first) & (q + d <= start - gap)
            if train
            else (q >= start) & ((q - start) % d == 0)
        )
        site = j[rows]
        day = q[rows]
        hist = []
        if task == "electricity":
            early = ts.get_loc("2013-01-01")
            scale0 = np.nanmean(y[:, : early - 1], axis=(1, 2))
            norm = scale0[site]
        else:
            norm = s[rows]
        for r in rows:
            pool = np.flatnonzero((j == j[r]) & (q + d <= q[r] - gap))
            pool = pool[-28:] if task == "electricity" else pool[(q[r] - q[pool]) % 7 == 0][-28:]
            assert 20 <= len(pool) <= 28
            chosen = pool[np.floor(GRID * len(pool)).astype(int)]
            hist.append(chosen)
        hist = np.stack(hist)
        assert np.all(q[hist] + d <= day[:, None] - gap)
        assert np.all(j[hist] == site[:, None])
        hist_end = q[hist].max(1) + d - 1
        z = truth[rows] / norm[:, None]
        raw = truth[hist] / norm[:, None, None]
        margins = forecast[rows].transpose(0, 2, 1) / norm[:, None, None]
        rank = gather(margins, ranks(e[hist]))
        np.testing.assert_array_equal(np.sort(rank, axis=1), margins)
        alternative = gather(margins, ranks(raw))
        np.testing.assert_array_equal(np.sort(alternative, axis=1), margins)
        meta = pd.DataFrame(
            dict(j=site, cluster=site, day=day, b=(day - start) // 14, week=ts[day].dayofweek)
        )
        if task == "electricity":
            expected = pd.read_csv(
                LOCAL / "electricity" / ("train" if train else "test") / "index.csv"
            )
            expected = expected[expected.day <= start - 2] if train else expected
            np.testing.assert_array_equal(
                meta[["j", "day"]].to_numpy(), expected[["j", "day"]].to_numpy()
            )
            np.testing.assert_allclose(
                z,
                np.load(
                    LOCAL / "electricity" / ("train" if train else "test") / "y.npy", mmap_mode="r"
                )[expected.index],
            )
        elif not train:
            assert len(day) == META.loc[task]["windows"] * len(y)
            np.testing.assert_allclose(
                (z * norm[:, None]).reshape(len(y), -1), y[:, start:].reshape(len(y), -1)
            )
        data.append((meta, rank, raw, z, int(np.min(day - hist_end))))
    tr, te = data
    assert tr[0].day.max() + d <= te[0].day.min() - gap
    audit = dict(
        task=task,
        series=len(y),
        slots=d * y.shape[2],
        labels=labels,
        prior_last=ts[last],
        first_archive=ts[stop],
        fit_cases=len(tr[0]),
        fit_first=ts[tr[0].day.min()],
        fit_last=ts[tr[0].day.max() + d - 1],
        test_cases=len(te[0]),
        test_first=ts[te[0].day.min()],
        test_last=ts[te[0].day.max() + d - 1],
        min_days_from_donor_end=min(tr[-1], te[-1]),
        prior_missing=np.isnan(y).sum(),
    )
    pd.DataFrame([audit]).to_csv(HERE / (task + "_chronology.csv"), index=False)
    return tr[:4], te[:4]
