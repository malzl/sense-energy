"""Forecast a held-out trust's complete aggregate meter curve directly or by summing sites."""

import sys

import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model

from sense_energy.analysis.trust_transfer import score_transfer
from sense_energy.config import REPORTS_DIR
from sense_energy.experiments.trust_transfer import OUTPUT, schedule
from sense_energy.experiments.trust_transfer_data import WINDOWS, load_transfer_panel


def run(family):
    out = REPORTS_DIR / "foundation_comparison"
    panel = load_transfer_panel()
    kw = 2 * panel.actual
    trust = panel.cohort.loc[kw.columns, "trust_id"]
    totals = pd.DataFrame(
        {
            t: kw[trust.index[trust.eq(t)]].sum(axis=1, min_count=int(trust.eq(t).sum()))
            for t in trust.unique()
        }
    )
    dates = schedule(panel)["test"]
    test = kw.index[np.concatenate([o.target_pos for o in dates])]
    model = load_new_model(family)
    site, curves = {}, {}
    for w in WINDOWS:
        length = max(o.history_stop - o.history_start[w] for o in dates)
        h = max(o.target_pos[-1] - o.history_stop + 1 for o in dates)
        rows, coords = [], []
        for o in dates:
            x = totals.iloc[o.history_start[w] : o.history_stop].to_numpy(np.float32).T
            ok = np.isfinite(x).mean(axis=1) >= 0.8
            rows.append(np.pad(x[ok], ((0, 0), (length - x.shape[1], 0)), constant_values=np.nan))
            coords.append((totals.columns[ok], o.target_pos - o.history_stop))
        q = run_new_model(family, np.concatenate(rows), int(h), None, 48, [0.5], model)[0][:, :, 0]
        pos = 0
        parts = []
        for o, (ids, steps) in zip(dates, coords, strict=True):
            parts.append(
                pd.DataFrame(
                    q[pos : pos + len(ids), steps].T, index=kw.index[o.target_pos], columns=ids
                )
            )
            pos += len(ids)
        arm = f"{family}_{w}w"
        curves[arm] = pd.concat(parts).reindex(columns=totals.columns)
        site[arm] = pd.read_parquet(out / f"{arm}.parquet").xs("q50", level=1, axis=1).loc[test]
    power = 0.2 * kw.iloc[dates[0].history_start[2] : dates[0].history_stop].mean()
    results = score_transfer(
        kw.loc[test],
        site,
        trust,
        curves,
        power,
        split="test",
        direct_peaks=pd.read_parquet(OUTPUT / "direct_peaks.parquet"),
    )
    for measure in ("summary", "trust_scores", "trust_days"):
        results[measure].to_csv(out / f"{family}_trust_curve_{measure}.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
