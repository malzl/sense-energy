"""Descriptive within-calendar contrasts by reported generation and installation."""

import numpy as np
import pandas as pd
from decisions import screen
from study import V2, acute, cohorts, scale, w, write


def run():
    date = w.date
    hist = (date >= "2023-06") & (date < "2025-06") & ~w.clock
    with np.load(V2 / "inputs/temperature_test_d01.npz") as z:
        temp = z["past"].reshape(-1, 48, 77).astype(float)
    with np.load(V2 / "panel.npz") as z:
        regular = ~z["holiday"][::48].astype(bool) & ~w.clock
    bucket = (date.year * 12 + date.month) * 7 + date.dayofweek
    rows = []
    for period, days in [("prior", hist), ("test", date >= "2025-06")]:
        d, j = np.where(regular[:, None] & days[:, None] & w.valid[:, acute])
        j = acute[j]
        frame = pd.DataFrame(dict(j=j, d=d))
        stepped = (
            screen(frame, period == "prior")[0] if period == "test" else np.zeros(len(j), bool)
        )
        x = w.y[d, j]
        peaks = w.timing(x)
        scores = np.column_stack(
            [100 * peaks[:, 16:24].sum(1), 100 * peaks[:, 24:36].sum(1), 100 * x.max(1) / scale[j]]
        )
        for weather, slots, high in [
            ("hot afternoon", slice(24, 36), True),
            ("cold morning", slice(16, 24), False),
            ("cold day", slice(None), False),
        ]:
            v = temp[:, slots].mean(1)
            lo, hi = np.quantile(v[hist], [0.1, 0.9], axis=0)
            event = v[d, j] > hi[j] if high else v[d, j] < lo[j]
            ordinary = (v[d, j] >= lo[j]) & (v[d, j] <= hi[j])
            for clean in [False, True] if period == "test" else [False]:
                valid = ~stepped if clean else np.ones(len(d), bool)
                control = np.full_like(scores, np.nan)
                for k in acute:
                    eligible = (j == k) & valid
                    for b in np.unique(bucket[d[eligible & event]]):
                        take = eligible & (bucket[d] == b)
                        if (take & ordinary).any():
                            control[take & event] = scores[take & ordinary].mean(0)
                for group, mask in cohorts(j).items():
                    eligible = mask & valid & event
                    take = eligible & np.isfinite(control[:, 0])
                    ids = np.unique(j[take])
                    if not len(ids):
                        continue
                    active = np.array([scores[take & (j == k)].mean(0) for k in ids])
                    base = np.array([control[take & (j == k)].mean(0) for k in ids])
                    for i, k in enumerate(["morning", "afternoon", "peak size"]):
                        changes = (active - base)[:, i]
                        rows.append(
                            dict(
                                period=period,
                                group=group,
                                weather=weather,
                                no_step=clean,
                                measure=k,
                                sites=len(ids),
                                trusts=w.r.trust.iloc[ids].nunique(),
                                eligible=eligible.sum(),
                                matched=take.sum(),
                                event=active[:, i].mean(),
                                control=base[:, i].mean(),
                                difference=changes.mean(),
                                increased=(changes > 1e-8).sum(),
                                omit_min=(changes.sum() - changes.max()) / (len(ids) - 1)
                                if len(ids) > 1
                                else np.nan,
                                omit_max=(changes.sum() - changes.min()) / (len(ids) - 1)
                                if len(ids) > 1
                                else np.nan,
                            )
                        )
    write("weather_match", rows)


if __name__ == "__main__":
    run()
