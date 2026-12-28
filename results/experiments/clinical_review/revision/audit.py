"""Recount imports, engineering groups and the holiday and visits denominators."""

import json
import sys

import numpy as np
import pandas as pd
from study import BASE, HERE, V2, acute, bank_holidays, cohorts, load_panel, w, write

sys.path.insert(0, str(BASE.parents[1] / "papers/clinical_forecasting/visits"))
from visits_data import ATTRIBUTION, mean, paired_days, source

a, r = load_panel()
ok = np.isfinite(a["y"])
h = bank_holidays()
h = h[(h >= "2022-12-07") & (h <= "2025-05-31")]
e = pd.read_parquet(V2 / "inputs/events.parquet")
inc = e[e.group.eq("holiday")].day.unique()
inc = h.intersection(inc)
d = w.date
assert len(h) == 24 and len(inc) == 22
assert np.all(a["holiday"][::48][d.isin(h)])
meta = dict(
    site_half_hours=int(ok.sum()),
    excluding_clock_dates=int(ok[~a["clock_change"].astype(bool)].sum()),
    clock_dates=int(w.clock.sum()),
    meters=int(r.meters.sum()),
    sites=len(r),
    holidays=len(h),
    in_event_study=len(inc),
    outside_event_study=list(h.difference(inc).strftime("%Y-%m-%d")),
)
print(meta)
(HERE / "counts.json").write_text(json.dumps(meta, indent=2))
rows = []
sets = {k: acute[v] for k, v in cohorts(acute).items()}
sets.update(
    {
        "other inpatient": np.flatnonzero(r.inpatient & ~r.acute),
        "other clinical": np.flatnonzero(~r.inpatient & ~r.acute),
    }
)
for period, when in [("prior", (d >= "2023-06") & (d < "2025-06")), ("test", d >= "2025-06")]:
    for k, js in sets.items():
        days = when & (d.dayofweek < 5) & ~a["holiday"][::48].astype(bool)
        i, j = np.where(w.valid[:, js] & days[:, None])
        t = w.timing(w.y[i, js[j]])[:, 16:24].sum(1)
        by = pd.Series(t).groupby(j).mean() * 100
        rows.append(
            dict(
                period=period,
                group=k,
                sites=len(by),
                n=len(t),
                mean=by.mean(),
                median=by.median(),
                pooled=t.mean() * 100,
                lo=by.min(),
                hi=by.max(),
            )
        )
write("morning", rows)
days, holiday, change, paired, visits = paired_days()
all_counts, campus, _, unique = source()
other = all_counts.drop(columns=unique.loc[r.loc[r.site.isin(unique.index), "site"]].to_numpy())
assert other.shape == (366, 602)
wk = (days.weekday < 5) & ~holiday
dec = (days.month == 12) & wk
nov = (days.month == 11) & wk
rows = []
for nm, x in [
    ("paired visits", paired[:, :, 0]),
    ("paired import", paired[:, :, 1]),
    ("linked visits", visits),
    ("remaining polygons", other.to_numpy(dtype=float)),
    (
        "paired visits per other polygon visit",
        paired[:, :, 0] / other.sum(axis=1).to_numpy()[:, None],
    ),
    ("campus series", campus.to_numpy(dtype=float)),
]:
    for span, take in [
        ("Dec", dec),
        ("Dec 1-20", dec & (days.day <= 20)),
        ("Dec 21-31", dec & (days.day > 20)),
        ("Nov", nov),
    ]:
        for ref, den in [("2024", wk), ("Nov", nov)]:
            v = 100 * mean(x[take]) / np.where(mean(x[den]) > 0, mean(x[den]), np.nan)
            lo, mid, hi = np.nanpercentile(v, [25, 50, 75])
            rows.append(
                dict(
                    series=nm,
                    span=span,
                    reference=ref,
                    dates=take.sum(),
                    n=np.isfinite(v).sum(),
                    p25=lo,
                    median=mid,
                    p75=hi,
                    above100=(v > 100).sum(),
                    above125=(v > 125).sum(),
                    attribution=ATTRIBUTION,
                )
            )
write("visits", rows)
