"""Scores of the holiday study (protocol H1-H5) on the event cases.

A case is one site-day. Its loss is the mean WIS over its scored slots divided by the site's fixed
pre-test mean import, in percent. A date's estimate is the equal-site mean over its cases; the
estimand is the mean over dates. Paired differences use identical cases. Inference resamples
holiday periods (Christmas to New Year, Easter, single days) with replacement, 3,999 draws, and
reports the range of leave-one-period-out estimates.
"""

import numpy as np
import pandas as pd
from common import MEDIAN, OUT, WIS_INDEX, load_panel
from score import wis

DRAWS = 3999


def events():
    return pd.read_parquet(OUT / "inputs/events.parquet")


def forecasts(name, lead=1):
    return np.load(OUT / "forecasts" / f"events_d{lead:02d}" / f"{name}.npy")


def case_losses(q, cases, a=None, roster=None):
    """Per-case scaled WIS, bias of the median and 80% coverage (NaN when no scored slot)."""
    if a is None:
        a, roster = load_panel()
    t = cases["first"].to_numpy()[:, None] + np.arange(48)
    y = a["y"][t, cases.j.to_numpy()[:, None]].astype("float64")
    ok = np.isfinite(y)
    q = np.asarray(q, dtype="float64")
    scale = roster.set_index("j").scale_kwh.reindex(cases.j).to_numpy()
    w = np.full(y.shape, np.nan)
    yy = np.where(ok, y, 0.0)
    w[ok] = wis(yy[ok], q[ok][:, WIS_INDEX])
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame(
            {
                "wis": 100 * np.nansum(w, 1) / n / scale,
                "bias": 100 * np.nansum(np.where(ok, q[:, :, MEDIAN] - yy, np.nan), 1) / n / scale,
                "cover80": 100
                * np.nansum(np.where(ok, (q[:, :, 1] <= yy) & (yy <= q[:, :, -2]), np.nan), 1)
                / n,
                "slots": n,
            }
        )
    out.loc[n == 0, ["wis", "bias", "cover80"]] = np.nan
    return out


def date_means(values, cases):
    df = pd.DataFrame({"day": cases.day.to_numpy(), "period": cases.period.to_numpy(), "v": values})
    df = df.dropna()
    return df.groupby(["period", "day"]).v.mean().reset_index()


def estimate(values, cases, seed=413):
    """Mean over dates of the equal-site mean, with a period-cluster bootstrap and LOPO range."""
    d = date_means(values, cases)
    est = d.v.mean()
    periods = d.period.unique()
    by = {p: d.v[d.period.eq(p)].to_numpy() for p in periods}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(DRAWS):
        pick = rng.choice(periods, len(periods), replace=True)
        boots.append(np.concatenate([by[p] for p in pick]).mean())
    lopo = [d.v[d.period.ne(p)].mean() for p in periods]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(
        estimate=est,
        lo=lo,
        hi=hi,
        lopo_min=min(lopo),
        lopo_max=max(lopo),
        dates=len(d),
        periods=len(periods),
        dates_better=int((d.v < 0).sum()),
        cases=int(np.isfinite(values).sum()),
    )
