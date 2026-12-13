"""Audit the weekend reduction and paired contrasts for the numerical controls."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "experiments/hospital_forecast_v2"


def weekend():
    a = dict(np.load(D / "panel.npz"))
    r = pd.read_csv(D / "roster.csv").sort_values("j")
    d = pd.to_datetime(a["day"][::48])
    allowed = (
        (d >= "2023-06-01")
        & (d <= "2025-05-31")
        & ~a["clock_change"][::48].astype(bool)
        & ~a["holiday"][::48].astype(bool)
    )
    y = a["y"].astype(float).reshape(-1, 48, len(r))
    profiles = [
        np.nanmean(y[allowed & mask, 16:36], axis=0).mean(0)
        for mask in [d.weekday < 5, d.weekday >= 5]
    ]
    z = 100 * (1 - profiles[1] / profiles[0])
    idx = r.inpatient.to_numpy()
    by = [g.index.to_numpy() for _, g in r.groupby("trust", sort=True)]

    def difference(sel):
        return np.median(z[sel][~idx[sel]]) - np.median(z[sel][idx[sel]])

    draw = np.random.default_rng(413).integers(len(by), size=(3999, len(by)))
    diffs = [difference(np.concatenate([by[i] for i in v])) for v in draw]
    lo, hi = np.nanquantile(diffs, [0.025, 0.975])
    assert np.isfinite(diffs).all()
    return dict(
        name="weekend_noninpatient_minus_inpatient",
        n=len(by),
        estimate=difference(np.arange(len(r))),
        lo=lo,
        hi=hi,
    )


def main():
    out = [weekend()]
    x = pd.read_csv(HERE / "encoding_dates.csv").pivot(index="day", columns="arm", values="wis")
    assert len(x) == 16 and x.notna().all().all()
    ix = np.random.default_rng(413).integers(len(x), size=(3999, len(x)))
    for arm, base in [
        ("unit", "none"),
        ("negative", "none"),
        ("small", "none"),
        ("negative_small", "none"),
        ("sunday", "none"),
        ("weekday", "none"),
        ("sunday", "weekday"),
        ("small", "unit"),
        ("negative", "unit"),
    ]:
        v = (x[arm] - x[base]).to_numpy()
        lo, hi = np.quantile(v[ix].mean(1), [0.025, 0.975])
        out.append(
            dict(
                name=arm + "_minus_" + base,
                n=len(v),
                estimate=v.mean(),
                lo=lo,
                hi=hi,
                days_better=int(sum(v < 0)),
            )
        )
    t = pd.DataFrame(out)
    print(t.round(4).to_string(index=False))
    t.to_csv(HERE / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
