"""Pair the donor with another same-weekday region matched on native mass and patch count."""

import json
import sys

import numpy as np
import pandas as pd
import torch
from attention_cases import LENGTH, OUT, QS
from attention_forecast import load, predict, score
from attention_operator import TemporalIntervention
from attention_student import CachedTail


@torch.inference_mode()
def run(m):
    model = load(m)
    op = TemporalIntervention(m, model)
    df = pd.read_parquet(OUT / "cases.parquet")
    opt = json.loads((OUT / f"{m}_selection.json").read_text())
    cand = np.load(OUT / "eligible_donors.npy")
    with np.load(OUT / "cases.npz") as f:
        x, y, good, gap = [f[k] for k in ("x", "y", "good", "gap")]
    if not np.array_equal(cand[:, 0], good):
        raise ValueError("Donors and cases do not match")
    ps = op.ps
    h = int(gap.max() + 48)
    g = int(gap.min())
    if h != g + 48:
        raise ValueError("Expected fixed lead")
    rows = []
    groups = []
    case_rows = []
    ids = np.flatnonzero(df.split.eq("test"))
    for jj in np.array_split(ids, int(np.ceil(len(ids) / 32))):
        cache = CachedTail(m, model, op, x[jj], h)
        op.key_mass = []
        with cache.replay(), op.apply(good[jj], LENGTH, 0.0, "measure"):
            predict(model, m, x[jj], h)
        mass = np.mean(op.key_mass, axis=0)
        starts = cand[jj]
        mask = starts >= 0
        ticks = np.arange(LENGTH // ps) * ps
        region = (ticks[None, None, :] + ps > starts[:, :, None]) & (
            ticks[None, None, :] < starts[:, :, None] + 48
        )
        count = region.sum(axis=2)
        p = np.einsum("bck,bk->bc", region, mass[:, : len(ticks)])
        mask &= count == count[:, :1]
        mask[:, 0] = False
        ix = np.where(mask, abs(p - p[:, :1]), np.inf).argmin(axis=1)
        valid = mask.any(axis=1)
        idx = np.arange(len(jj))
        placebo = starts[idx, ix]
        case_rows.append(
            df.iloc[jj].assign(
                equal_size_alternative=valid,
                native_mass=p[:, 0],
                alternative_mass=np.where(valid, p[idx, ix], np.nan),
            )
        )

        def steer(reg, b, cache=cache):
            if not b:
                return cache.native[:, g:]
            with cache.replay(), op.apply(reg, LENGTH, b):
                return predict(model, m, cache.x, h)[:, g:]

        native = cache.native[:, g:]
        bias = steer(good[jj], opt["beta"])
        ext = (
            native
            + (opt["weight"] * (x[jj[:, None], good[jj, None] + np.arange(48)] - native[:, :, 4]))[
                :, :, None
            ]
        )
        fixed = steer(good[jj], np.log(2))
        bad = steer(placebo, np.log(2))
        scale = df.scale.to_numpy()[jj]
        for arm, q in (
            ("native", native),
            ("biased", bias),
            ("external", ext),
            ("fixed_double_odds", fixed),
            ("mass_matched_wrong", bad),
        ):
            err = (y[jj, :, None] - q) / scale[:, None, None]
            pin = 100 * np.maximum(QS * err, (QS - 1) * err).mean(axis=2)
            cov = 100 * ((q[:, :, 0] <= y[jj]) & (y[jj] <= q[:, :, -1]))
            width = 100 * (q[:, :, -1] - q[:, :, 0]) / scale[:, None]
            for k in range(4):
                sl = slice(12 * k, 12 * k + 12)
                groups.append(
                    df.iloc[jj].assign(
                        arm=arm,
                        local_hours=f"{6 * k:02d}–{6 * k + 6:02d}",
                        pinball_pct=pin[:, sl].mean(axis=1),
                        coverage_pct=cov[:, sl].mean(axis=1),
                        width_pct=width[:, sl].mean(axis=1),
                        matched=valid,
                    )
                )
            rows.append(
                df.iloc[jj[valid]].assign(arm=arm, pinball_pct=100 * score(q, y[jj], scale)[valid])
            )
    pd.concat(rows).to_parquet(OUT / f"{m}_mass_matched.parquet", index=False)
    pd.concat(case_rows).to_parquet(OUT / f"{m}_placebo_balance.parquet", index=False)
    pd.concat(groups).to_parquet(OUT / f"{m}_lead_scores.parquet", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
