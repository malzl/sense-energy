"""Refit the direct quantile LightGBM in separate processes for independent forecast blocks."""

import argparse
import json
import multiprocessing as mp
import time
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
from common_direct import HERE, LEVELS, panel
from tree_direct import build


def init_worker(inputs):
    global state
    state = inputs


def fit_block(block):
    X, c, sub, use, target, anchor, scale, steps, params, resume = state
    issue = (
        pd.Timestamp("2025-06-01")
        + timedelta(days=28 * int(block))
        - timedelta(hours=7, minutes=30)
    )
    keep = use & (c.day + timedelta(days=1) <= issue)
    take = sub.slotday // 28 == block
    idx = sub.source[take].to_numpy()
    xx = X.loc[idx]
    assert (sub.issue[take] >= issue).all() and c.day[keep].max() + timedelta(days=1) <= issue
    record = dict(
        block=int(block),
        fitted=int(keep.sum()),
        forecast=int(take.sum()),
        issue=str(issue),
        latest_target=str(c.day[keep].max()),
    )
    path = HERE / f"refit_block_{block:02d}.npz"
    if resume and path.exists():
        with np.load(path) as old:
            assert np.array_equal(old["levels"], LEVELS)
            assert np.array_equal(old["case_index"], sub.index[take])
            preds = old["quantiles"]
            assert preds.shape == (len(idx), len(LEVELS)) and np.isfinite(preds).all()
            assert np.all(np.diff(preds, axis=1) >= 0)
        print("Reused completed block", block, flush=True)
        return record, take.to_numpy(), preds
    training = lgb.Dataset(X[keep], label=target[keep], categorical_feature=["site", "dow"])
    q = np.zeros((len(idx), len(LEVELS)))
    start = time.monotonic()
    for k, p in enumerate(LEVELS):
        checkpoint = HERE / f"checkpoint_{block:02d}_{k:02d}.npz"
        if resume and checkpoint.exists():
            with np.load(checkpoint) as saved:
                assert np.array_equal(saved["case_index"], sub.index[take])
                assert saved["steps"] == steps[k] and saved["p"] == p
                q[:, k] = saved["residual"]
            continue
        model = lgb.train({**params, "alpha": p}, training, steps[k])
        q[:, k] = model.predict(xx, num_threads=params["num_threads"])
        if resume:
            tmp = checkpoint.with_suffix(".tmp.npz")
            np.savez(tmp, case_index=sub.index[take], p=p, steps=steps[k], residual=q[:, k])
            tmp.replace(checkpoint)
        print(
            "Block",
            int(block),
            "level",
            p,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    preds = np.maximum(0, np.sort((q + anchor[idx, None]) * scale[idx, None], axis=1))
    assert np.isfinite(preds).all()
    tmp = HERE / f"writing_refit_{block:02d}.npz"
    np.savez(
        tmp,
        case_index=sub.index[take],
        levels=LEVELS,
        quantiles=preds,
    )
    tmp.replace(path)
    return record, take.to_numpy(), preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads-per-fit", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed blocks only for an interrupted run with the same model settings.",
    )
    args = parser.parse_args()
    c, _, sub = panel()
    X, y, scale = build(c)
    use = c.eligible & ~c.clock_change & c.observed.eq(48) & c.usable
    anchor = X.weekday_med_4.fillna(X.workload).fillna(1).to_numpy()
    target = y - anchor
    assert np.isfinite(target[use]).all()
    params = dict(
        objective="quantile",
        metric="quantile",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=80,
        feature_fraction=0.9,
        verbosity=-1,
        seed=413,
        deterministic=True,
        force_col_wise=True,
        num_threads=args.threads_per_fit,
    )
    if not (HERE / "direct_lightgbm.npz").exists():
        raise FileNotFoundError("Fit tree_direct.py first.")
    validation = json.loads((HERE / "validation.json").read_text())
    assert validation["levels"] == LEVELS
    steps = validation["iterations"]
    print("validation rounds", steps, flush=True)
    q = np.full((len(sub), len(LEVELS)), np.nan)
    records = []
    inputs = X, c, sub, use, target, anchor, scale, steps, params, args.resume
    with mp.get_context("spawn").Pool(
        args.workers, initializer=init_worker, initargs=(inputs,)
    ) as pool:
        for record, take, preds in pool.imap_unordered(
            fit_block, sorted((sub.slotday // 28).unique(), reverse=True)
        ):
            assert np.isnan(q[take]).all()
            q[take] = preds
            records.append(record)
            print(record, flush=True)
    assert np.isfinite(q).all()
    tmp = HERE / "direct_lightgbm_refit.tmp.npz"
    np.savez(tmp, case_index=sub.index.to_numpy(), levels=LEVELS, quantiles=q)
    tmp.replace(HERE / "direct_lightgbm_refit.npz")
    meta = dict(
        params=params,
        features=X.columns.tolist(),
        levels=LEVELS,
        train=int((use & c.split.eq("train")).sum()),
        validation=int((use & c.split.eq("validation")).sum()),
        iterations=steps,
        refits=sorted(records, key=lambda r: r["block"]),
    )
    (HERE / "fitting.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
