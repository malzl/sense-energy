"""Day-ahead coincident trust peaks by calendar class on complete observed trust-days."""

import zlib

import numpy as np
import pandas as pd
from copula import MEMBERS, Copulas, error_ranks, grids, groups, pack
from copula_dates import historical_issues
from copula_scores import score_day
from design import DATES, TZ, load
from special_day_calendar import calendar_for

LEVELS21 = np.r_[0.01, np.arange(1, 20) / 20, 0.99]
METRICS = [
    "peak_ncrps",
    "peak_crps_kwh",
    "peak_bias_kwh",
    "peak_coverage80",
    "peak_width80_kwh",
    "peak_timing_mae_h",
    "aggregate_ncrps",
    "aggregate_coverage80",
]


def run(study):
    out, k, a = load(study)
    destination = out / "special_days"
    dense = pd.read_parquet(destination / "daily_issues.parquet")
    hist = historical_issues(k)
    if (hist.day.max() + pd.Timedelta(days=1)).tz_localize(TZ) > dense.issue.min():
        raise ValueError("Historical donor outcomes must be closed before any test forecast")
    _, yh, qh = pack(hist, np.load(out / "copula_history/chronos2_load.npy", mmap_mode="r"), a)
    local = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    fitted = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scale = np.nanmean(a["y"][fitted], axis=0, dtype="float64")
    ranks = error_ranks(yh, qh, scale)
    curves = {}
    for arm, prefix in [
        ("load", "daily"),
        ("calendar", "daily_calendar"),
        ("proximity", "daily_proximity"),
    ]:
        dates, y, curves[arm] = pack(
            dense, np.load(destination / (prefix + "_native.npy"), mmap_mode="r"), a, LEVELS21
        )
    rows = []
    for group, trust, js in groups(pd.read_csv(out / "roster.csv"), yh):
        if group != "trust":
            continue
        training = ranks[:, :, js]
        donors = np.isfinite(training).all(axis=(1, 2)).sum()
        if donors < 8:
            continue
        cop = Copulas(training)
        for i in np.flatnonzero(np.isfinite(y[:, :, js]).all(axis=(1, 2))):
            day = pd.Timestamp(dates[i])
            rng = np.random.default_rng([413, zlib.crc32(trust.encode()), day.toordinal()])
            rank = next(
                template for method, template in cop.ranks(rng, MEMBERS) if method == "empirical"
            )
            for arm, q in curves.items():
                paths = np.take_along_axis(grids(q[i][:, js], MEMBERS, LEVELS21), rank, axis=0)
                stats = score_day(paths, y[i][:, js], scale[js])
                stats["peak_bias_kwh"] = (
                    np.median(paths.sum(axis=2).max(axis=1)) - stats["peak_actual_kwh"]
                )
                rows.append(
                    dict(
                        study=study,
                        day=day,
                        trust=trust,
                        sites=len(js),
                        donors=donors,
                        arm=arm,
                        **{v: stats[v] for v in METRICS},
                    )
                )
    frame = pd.DataFrame(rows).merge(
        calendar_for(study), on="day", how="left", validate="many_to_one"
    )
    summary = []
    for dim in ("calendar_class", "calendar_kind", "proximity_band", "clean_normal"):
        for (arm, label), f in frame.groupby(["arm", dim]):
            by = f.groupby("trust")[METRICS].mean().mean()
            summary.append(
                dict(
                    study=study,
                    arm=arm,
                    dimension=dim,
                    group=label,
                    dates=f.day.nunique(),
                    trust_days=len(f),
                    trusts=f.trust.nunique(),
                    **by,
                )
            )
    frame.to_csv(destination / "dense_trust_days.csv", index=False)
    pd.DataFrame(summary).to_csv(destination / "dense_trust_summary.csv", index=False)


if __name__ == "__main__":
    for study in DATES:
        run(study)
