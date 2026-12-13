"""Lock matched local donor windows and chronological folds before testing attention."""

import json

import numpy as np
import pandas as pd
from meter_replay import original_readings

from sense_energy.config import DATA_DIR, REPORTS_DIR
from sense_energy.experiments import poc
from sense_energy.experiments.forecast_probe import setup

OUT = REPORTS_DIR / "attention_steering"
LENGTH = 2016
QS = np.arange(1, 10) / 10
FOLDS = {
    "train": ("2024-06-01", "2024-12-15", 10),
    "dev": ("2025-02-01", "2025-04-10", 5),
    "test": ("2025-06-01", "2026-05-08", 5),
}


def run():
    OUT.mkdir(exist_ok=True)
    cfg, panel = setup()
    # Period starts label the readings. This lag makes the final half-hour
    # finish, rather than begin, at the 16:30 local issuance.
    cfg = {**cfg, "data_lag_periods": 1}
    y, *_ = original_readings(DATA_DIR, panel.y_raw[panel.sites])
    data = []
    meta = []
    alternatives = []
    last = None
    dates = {
        d: g.to_numpy()
        for d, g in pd.Series(np.arange(len(y)), index=panel.local_date).groupby(level=0)
    }
    for split, (start, end, stride) in FOLDS.items():
        origins = poc.make_origins(panel, cfg, start, end, stride)
        if last is not None and origins[0].origin_pos - LENGTH + 1 <= last:
            raise ValueError("Raw windows overlap the previous fold")
        last = origins[-1].target_pos[-1]
        for o in origins:
            if len(o.target_pos) != 48:
                continue
            first = o.origin_pos - LENGTH + 1
            gap = int(o.target_pos[0] - o.origin_pos - 1)
            candidates = []
            for week in range(1, 6):
                prev = dates.get(pd.Timestamp(o.target_day) - pd.Timedelta(weeks=week))
                if prev is None or len(prev) != 48:
                    continue
                begin = int(prev[0])
                ref = np.arange(begin - gap - 48, begin - gap)
                if ref[0] >= first and prev[-1] <= o.origin_pos:
                    candidates.append((begin - first, y[ref], y[prev]))
            if len(candidates) < 2:
                continue
            x = y[first : o.origin_pos + 1].T.copy()
            observed = y[o.target_pos].T
            recent = x[:, -48:]
            score = np.stack([np.nanmean(abs(recent - a.T), axis=1) for _, a, _ in candidates])
            available = np.stack(
                [np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0) for _, a, b in candidates]
            )
            ok = np.isfinite(x).mean(axis=1) >= 0.9
            ok &= (
                np.isfinite(observed).all(axis=1)
                & np.isfinite(recent).all(axis=1)
                & (available.sum(axis=0) >= 2)
                & (np.nanmean(x, axis=1) > 0)
            )
            for j in np.flatnonzero(ok):
                order = np.flatnonzero(available[:, j])
                order = order[np.argsort(score[order, j], kind="stable")]
                good, bad, weekly = [
                    candidates[k][0]
                    for k in (order[0], order[-1], np.flatnonzero(available[:, j])[0])
                ]
                alternatives.append([candidates[k][0] for k in order] + [-1] * (5 - len(order)))
                data.append((x[j], observed[j], good, bad, weekly, gap))
                meta.append((split, str(o.target_day), panel.sites[j], gap, np.nanmean(x[j])))
    frame = pd.DataFrame(meta, columns=["split", "day", "site", "gap", "scale"])
    if set(frame.split) != set(FOLDS):
        raise ValueError("Missing evaluation fold")
    frame.to_parquet(OUT / "cases.parquet", index=False)
    np.save(OUT / "eligible_donors.npy", np.asarray(alternatives, np.int32))
    np.savez_compressed(
        OUT / "cases.npz",
        **{
            name: np.asarray(value, dtype=np.float32 if i < 2 else np.int32)
            for i, (name, value) in enumerate(
                zip(
                    ("x", "y", "good", "wrong", "weekly", "gap"),
                    zip(*data, strict=True),
                    strict=True,
                )
            )
        },
    )
    (OUT / "design.json").write_text(
        json.dumps(
            {
                "folds": FOLDS,
                "sites": len(panel.sites),
                "primary": "mean pinball across nine quantiles and 48 half-hours, divided by historic mean load, equal sites within each date and equal dates",
                "primary_internal": "dev-optimal beta in [0, log(2), -log(2), log(4), -log(4)] on nearest matured continuation, last temporal attention layer",
                "external_shift": "point quantiles shifted toward retrieved donor by dev-selected weight [0,.1,.25,.5,1]",
                "history_half_hours": LENGTH,
                "actuals": "original simultaneous positive readings at every active site meter",
                "eligible": "at least two complete same-weekday donor continuations, 90% observed context, complete target and last 24 hours",
                "uncertainty": "paired circular blocks of nine scheduled origins (45 days), keeping all sites together",
                "selection": "Donors use only readings completed by their forecast issue. Hyperparameter selection uses earlier development targets. This estate informed earlier research.",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        frame.groupby("split").agg(
            tasks=("day", "size"), dates=("day", "nunique"), sites=("site", "nunique")
        )
    )


if __name__ == "__main__":
    run()
