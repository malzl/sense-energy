"""Decompose the observed peak gap at all three levels on exactly the same days.
Run from the repository root with the project Python. Only aggregated results are written.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from meter import OUT, ROOT, input_panel

HERE = Path(__file__).resolve().parent
multi, _, meter, days, clock, _ = input_panel()
trusts = pd.read_parquet(
    ROOT / "results/experiments/icml_scout/tomography/cache/base_c8192_test_trust/cases.parquet"
)
roster = pd.read_csv(OUT / "roster.csv").set_index("j")
with np.load(OUT / "panel.npz") as data:
    y = data["y"].astype(float).reshape(-1, 48, len(roster))
assert y.shape[0] == len(days)
records = []
for trust, g in trusts.groupby("trust"):
    members = g.members.iloc[0]
    full = roster.index[roster.trust == trust].to_numpy()
    np.testing.assert_array_equal(members, full)
    targets = g["first"].to_numpy() // 48
    targets = targets[~clock[targets]]
    group = y[targets][:, :, members]
    v = np.concatenate(
        [meter[k][targets] if k in meter else y[targets, :, k, None] for k in members], axis=2
    )
    assert np.isfinite(v).all() and v.shape[-1] == roster.loc[members, "meters"].sum()
    assert np.allclose(v.sum(2), group.sum(2), rtol=1.0e-6)
    # Calculate all three quantities in the same precision to avoid rounding in site sums.
    group = np.stack(
        [meter[k][targets].sum(2) if k in meter else y[targets, :, k] for k in members], axis=2
    )
    m = v.max(1).sum(1)
    s = group.max(1).sum(1)
    t = group.sum(2).max(1)
    assert np.all(m >= s - 1.0e-9) and np.all(s >= t - 1.0e-9) and np.all(t > 0)
    assert np.allclose((m - s) + (s - t), m - t)
    at = group.sum(2).argmax(1)
    c = np.take_along_axis(group, at[:, None, None], axis=1)[:, 0]
    records.append(
        pd.DataFrame(
            dict(
                day=days[targets],
                trust=trust,
                meters=v.shape[-1],
                sites=len(members),
                within=100 * (m - s) / m,
                across=100 * (s - t) / m,
                overall=100 * (m - t) / m,
                from_sites=100 * (s - t) / s,
                simultaneous_high=100 * ((group == group.max(1, keepdims=True)).all(2)).any(1),
                near_high=100 * (c >= 0.9 * group.max(1)).all(1),
                all_within=100 * ((group >= 0.9 * group.max(1, keepdims=True)).all(2)).any(1),
            )
        )
    )
f = pd.concat(records, ignore_index=True)
assert len(f) == 2269
metrics = [
    "within",
    "across",
    "overall",
    "from_sites",
    "simultaneous_high",
    "near_high",
    "all_within",
]
out = []
for label, sub in [
    ("all", f),
    ("three_levels", f[f.meters > f.sites]),
    ("single_meter_sites", f[f.meters == f.sites]),
]:
    unit = sub.groupby("trust")[["meters", "sites"]].first()
    dates = ((sub.day - sub.day.min()).dt.days // 14).to_numpy()
    rng = np.random.default_rng(413)
    time = rng.exponential(size=(3999, dates.max() + 1))
    w = rng.exponential(size=(3999, len(unit)))
    w /= w.sum(axis=1, keepdims=True)
    rep = np.zeros((3999, len(metrics)))
    for n, name in enumerate(unit.index):
        take = sub.trust == name
        x = time[:, dates[take]]
        rep += w[:, n, None] * (x / x.sum(1, keepdims=True) @ sub.loc[take, metrics].to_numpy())
    est = sub.groupby("trust")[metrics].mean().mean()
    for i, k in enumerate(metrics):
        lo, hi = np.percentile(rep[:, i], [2.5, 97.5])
        out.append(
            dict(
                sample=label,
                trusts=len(unit),
                sites=unit.sites.sum(),
                meters=unit.meters.sum(),
                cases=len(sub),
                dates=sub.day.nunique(),
                measure=k,
                mean=est[k],
                low=lo,
                high=hi,
            )
        )
table = pd.DataFrame(out)
print(table.round(3).to_string(index=False))
table.to_csv(HERE / "decomposition.csv", index=False, float_format="%.7f")
