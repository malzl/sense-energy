"""Frozen foundation-model forecasts on the v2 cases (run in the Chronos 3.0.0 environment).

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python \
        code/scripts/hospital_forecast_v2/foundation.py --set test --lead 1 \
        --arm large:32768:none large:32768:flag

An arm is family:context:covariates. Families: large, base (Chronos-3) and chronos2. Covariates:
``none`` (meter history only), ``flag`` (bank-holiday indicator, past and future), ``flag14``
(future flag, past flag only over the last 672 slots: older holidays unlabelled), ``temp``
(flag plus issued temperature; needs inputs/temperature_{set}_dXX.npz from weather.py) and
``tempclim`` (placebo: flag plus the site's slot-by-day-of-year climatology of the same past
series in place of every value; inputs/temperature_clim_{set}_dXX.npz from weather.py clim).

Every Chronos-3 arm uses one inference setting: cross_learning, symmetric averaging, trend
differencing and context upsampling all off (the setting text conditioning forces), bfloat16.
History starts at the later of (issue - context) and the site's first original reading.
Case sets: ``test`` = eligible test cases at the lead; ``events`` = the holiday study cases
(inputs/events.parquet, built by special_days.py); ``confirm`` = the H6 confirmation year Y2,
every eligible lead-1 case with a target day 2024-06-01 to 2025-05-31 (inputs/confirm.parquet,
built by weather.py confirm-set; history as for test). Forecasts of a set other than test go to
forecasts/{set}_dXX. Chunks are resumable and shared through lock files.
"""

import argparse
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/hospital_forecast_v2"
LEVELS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]
HUB = Path.home() / ".cache/huggingface/hub"
REVISIONS = {
    "large": "models--amazon--chronos-3-large",
    "base": "models--amazon--chronos-3-base",
    "chronos2": "models--amazon--chronos-2",
}


def snapshot(family):
    snaps = sorted((HUB / REVISIONS[family] / "snapshots").iterdir())
    if family == "large":
        snaps = [s for s in snaps if s.name == "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"]
    if family == "chronos2":
        snaps = [s for s in snaps if s.name == "29ec3766d36d6f73f0696f85560a422f50e8498c"]
    assert len(snaps) == 1, snaps
    return snaps[0]


def load(family):
    import torch

    if family == "chronos2":
        from chronos import Chronos2Pipeline

        return Chronos2Pipeline.from_pretrained(
            str(snapshot(family)), device_map="cuda", dtype=torch.bfloat16
        )
    from chronos import Chronos3Pipeline

    return Chronos3Pipeline.from_pretrained(
        str(snapshot(family)), device_map="cuda", dtype=torch.bfloat16
    )


def case_frame(case_set, lead):
    if case_set == "test":
        c = pd.read_parquet(OUT / "cases" / f"d{lead:02d}.parquet")
        return c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    c = pd.read_parquet(OUT / "inputs" / f"{case_set}.parquet")
    return c[c.lead.eq(lead)].reset_index(drop=True)


def inputs_for(arm, cases, a, start_of, temp, lo, hi):
    family, context, cov = arm
    items = []
    for i in range(lo, hi):
        last, j, first = (
            int(cases["last"].iloc[i]),
            int(cases.j.iloc[i]),
            int(cases["first"].iloc[i]),
        )
        horizon = first + 48 - last - 1
        begin = max(last - context + 1, start_of[j])
        target = a["hist"][begin : last + 1, j].astype("float32")
        if cov == "none":
            items.append(target)
            continue
        past = a["holiday"][begin : last + 1].astype("float32").copy()
        future = a["holiday"][last + 1 : last + 1 + horizon].astype("float32")
        if cov == "flag14":
            past[: max(0, len(past) - 672)] = 0.0
        pc, fc = {"holiday": past}, {"holiday": future}
        if cov in ("temp", "tempclim"):
            pc["temperature"] = temp["past"][begin : last + 1, j].astype("float32")
            fc["temperature"] = temp["future"][i, :horizon].astype("float32")
        items.append(dict(target=target, past_covariates=pc, future_covariates=fc))
    return items


def run(case_set, lead, arm, batch):
    import torch

    family, context, cov = arm
    name = f"{family}_c{context}_{cov}"
    dest = OUT / "forecasts" / (f"d{lead:02d}" if case_set == "test" else f"{case_set}_d{lead:02d}")
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / f"{name}.npy"
    if final.exists():
        return
    cases = case_frame(case_set, lead)
    with np.load(OUT / "panel.npz") as f:
        a = {k: f[k] for k in ("hist", "y", "holiday")}
    start_of = np.argmax(np.isfinite(a["y"]), axis=0)
    temp = None
    if cov in ("temp", "tempclim"):
        stem = {"temp": "temperature", "tempclim": "temperature_clim"}[cov]
        with np.load(OUT / "inputs" / f"{stem}_{case_set}_d{lead:02d}.npz") as f:
            temp = {k: f[k] for k in f.files}
    horizon = int((cases["first"] + 48 - cases["last"] - 1).max())
    steps = (cases["first"] - cases["last"] - 1).to_numpy()[:, None] + np.arange(48)
    parts = dest / f".{name}_chunks"
    parts.mkdir(exist_ok=True)
    chunk = 256
    model = None
    t0 = time.monotonic()
    done = 0
    for lo in range(0, len(cases), chunk):
        hi = min(lo + chunk, len(cases))
        path = parts / f"{lo:06d}.npy"
        lock = parts / f"{lo:06d}.lock"
        if path.exists() or lock.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        if model is None:
            model = load(family)
        items = inputs_for(arm, cases, a, start_of, temp, lo, hi)
        options = dict(
            prediction_length=horizon,
            quantile_levels=LEVELS,
            batch_size=batch,
            cross_learning=False,
        )
        if family != "chronos2":
            options.update(
                context_length=context,
                symmetric_averaging=False,
                trend_differencing=False,
                context_upsampling=False,
            )
        else:
            options.update(context_length=context)
        with torch.inference_mode():
            q, _ = model.predict_quantiles(items, **options)
        values = np.stack([x[0].float().cpu().numpy() for x in q])  # (n, horizon, levels)
        assert values.shape == (hi - lo, horizon, len(LEVELS)), values.shape
        out = np.take_along_axis(values, steps[lo:hi, :, None], axis=1).astype("float32")
        assert np.isfinite(out).all()
        with NamedTemporaryFile(dir=parts, suffix=".npy", delete=False) as tmp:
            np.save(tmp, out)
        Path(tmp.name).replace(path)
        lock.unlink()
        done += hi - lo
        rate = done / (time.monotonic() - t0)
        print(f"{name} D{lead} {case_set}: {hi}/{len(cases)} ({rate:.1f}/s)", flush=True)
    files = [parts / f"{lo:06d}.npy" for lo in range(0, len(cases), chunk)]
    if all(p.exists() for p in files):
        q = np.concatenate([np.load(p) for p in files])
        assert len(q) == len(cases)
        q = np.maximum(np.sort(q, axis=-1), 0)
        tmp = final.with_suffix(".tmp.npy")
        np.save(tmp, q)
        tmp.replace(final)
        for p in files:
            p.unlink()
        parts.rmdir()
        print(f"{name} D{lead} {case_set}: complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", default="test")
    p.add_argument("--lead", type=int, nargs="+", default=[1])
    p.add_argument("--arm", nargs="+", required=True)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(4)
    for spec in args.arm:
        fam, ctx, cv = spec.split(":")
        for ld in args.lead:
            run(args.set, ld, (fam, int(ctx), cv), args.batch)
