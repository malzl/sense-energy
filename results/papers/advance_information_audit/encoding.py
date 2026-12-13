"""Exploratory paired Chronos-3 Large test on 16 events with zero past flag slots.

Run with /home/malzn/fm-envs/chronos3/bin/python results/papers/advance_information_audit/encoding.py.
All data and model weights stay local. Save anonymous date averages only.
"""

import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "16"
import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "code/scripts/hospital_forecast_v2"))
import foundation as f  # noqa: E402

SEED, SIZE = 20261213, 12
CT = 672
Z = 1e-5 * np.sqrt(13)
OPTIONS = dict(
    prediction_length=63,
    quantile_levels=f.LEVELS,
    batch_size=32,
    cross_learning=False,
    context_length=CT,
    symmetric_averaging=False,
    trend_differencing=False,
    context_upsampling=False,
)


def sample(c, a):
    """Use a seed within each date. Selection uses calendar, eligibility and score availability only."""
    ix = np.flatnonzero(c.group.eq("holiday") & c.observed.gt(0))
    c = c.iloc[ix]
    past = c["last"].to_numpy()[:, None] + np.arange(1 - CT, 1)
    c = c[~a["holiday"][past].astype(bool).any(1)]
    assert c.day.nunique() == 16
    return c.groupby("day").sample(n=SIZE, random_state=SEED).sort_values(["day", "j"])


def items(arm, c, a):
    items = []
    for r in c.itertuples():
        past = np.arange(r.last - CT + 1, r.last + 1)
        future = np.arange(r.last + 1, r.first + 48)
        assert not a["holiday"][past].any()
        assert len(future) == 63 and a["holiday"][future].sum() == 48
        y = a["hist"][past, r.j].astype("float32")
        if arm == "none":
            items.append(y)
            continue
        v = {"unit": 1.0, "negative": -1.0, "small": Z, "negative_small": -Z}.get(arm, 1.0)
        x = np.zeros(CT, dtype="float32")
        if arm in ("weekday", "sunday"):
            back = 7 if arm == "weekday" else (r.day.weekday() + 1) % 7 + 7
            donor = r.first - back * 48
            x[(past >= donor) & (past < donor + 48)] = 1
            assert x.sum() == 48 and (arm != "sunday" or a["weekday"][donor] == 6)
        w = a["holiday"][future].astype("float32") * np.float32(v)
        items.append(
            dict(target=y, past_covariates={"holiday": x}, future_covariates={"holiday": w})
        )
    return items


def perf(c, a, scale, q):
    ix = [0, 1, 3, 6, 9, 11, 12]
    p = np.array(f.LEVELS)[ix]
    y = a["y"][c["first"].to_numpy()[:, None] + np.arange(48), c.j.to_numpy()[:, None]]
    den = scale[c.j.to_numpy()]
    d = y[..., None].astype(float) - q[:, :, ix]
    wis = 2 * np.nanmean(np.maximum(p * d, (p - 1) * d), axis=(1, 2))
    bias = -np.nanmean(d[:, :, 3], axis=1)
    return (
        pd.DataFrame(dict(day=c.day.to_numpy(), wis=100 * wis / den, bias=100 * bias / den))
        .groupby("day")
        .mean()
    )


def main():
    torch.set_num_threads(16)
    a = dict(np.load(f.OUT / "panel.npz"))
    scale = pd.read_csv(f.OUT / "roster.csv").set_index("j").sort_index().scale_kwh.to_numpy()
    c = sample(f.case_frame("events", 1), a)
    print("sample", len(c), c.j.nunique(), c.day.nunique(), flush=True)
    t = time.monotonic()
    path = HERE / "encoding_dates.csv"
    archive = f.OUT / "forecasts/events_d01"
    rows = []
    for name in ["none", "flag"]:
        q = np.load(archive / f"large_c672_{name}.npy")[c.index]
        rows.append(perf(c, a, scale, q).assign(arm="archive_" + name))
    model = Chronos3Pipeline.from_pretrained(
        str(f.snapshot("large")), device_map="cpu", dtype=torch.float32
    )
    for arm in ["none", "unit", "negative", "small", "negative_small", "weekday", "sunday"]:
        xs = items(arm, c, a)
        qs = []
        with torch.inference_mode():
            for i in range(0, len(xs), 16):
                q, _ = model.predict_quantiles(xs[i : i + 16], **OPTIONS)
                qs.extend([z[0, -48:].float().numpy() for z in q])
        q = np.maximum(0, np.sort(np.stack(qs), axis=-1))
        assert np.isfinite(q).all() and q.shape == (len(c), 48, 13)
        rows.append(perf(c, a, scale, q).assign(arm=arm))
        out = pd.concat(rows)
        out.to_csv(path)
        print(round(time.monotonic() - t, 1), arm, out.groupby("arm").mean(), flush=True)


if __name__ == "__main__":
    main()
