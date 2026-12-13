"""Historical trust peak clock and magnitude baselines on the long-lead joint-study dates."""

import sys

import numpy as np
import pandas as pd
from copula import groups, pack
from copula_dates import historical_issues
from copula_scores import _empirical_crps, _scalar_scores
from design import DATES, load
from horizon_comparisons import intervals, paired
from horizon_design import LEADS, TZ, at_lead, path_for
from horizon_joint import eligibility

METRICS = [
    "peak_timing_mae_h",
    "peak_timing_crps_h",
    "peak_crps_kwh",
    "peak_ncrps",
    "peak_coverage80",
    "peak_width80_kwh",
]


def original_days(out, base, keep, arrays, history=False):
    # Use the joint-study alignment routine; forecast quantiles are discarded.
    archive = np.load(path_for(out, "chronos2_load", 1, history=history), mmap_mode="r")
    days, y, _ = pack(base.loc[keep], archive[keep], arrays)
    return pd.DatetimeIndex(days), y


def measured_peaks(day_by_time_by_site):
    total = day_by_time_by_site.astype("float64").sum(axis=2)
    return total.argmax(axis=1) / 2, total.max(axis=1)


def run(study):
    out, issues, arrays = load(study)
    destination = out / "horizons"
    joint = pd.read_csv(destination / "trust_days.csv", parse_dates=["day"]).query(
        "pool == 'trust' and method == 'empirical'"
    )
    test = issues[issues.split.eq("test")]
    history = historical_issues(issues)
    cutoff = at_lead(test, arrays, max(LEADS)).issue.min()
    closed = (history.day + pd.Timedelta(1, unit="D")).dt.tz_localize(TZ) <= cutoff
    cdates, cy = original_days(out, history, closed & eligibility(history, arrays), arrays, True)
    tdates, ty = original_days(out, test, test.scheduled & eligibility(test, arrays), arrays)
    holiday = issues.groupby("day").holiday
    if holiday.nunique().gt(1).any():
        raise ValueError("Inconsistent bank holiday calendar")
    flags = holiday.first()
    ctype = (cdates.dayofweek >= 5) | flags.loc[cdates].to_numpy(bool)
    ttype = (tdates.dayofweek >= 5) | flags.loc[tdates].to_numpy(bool)
    roster = pd.read_csv(out / "roster.csv")
    scales = joint.groupby("group").site_scale_sum_kwh.first()
    support = (
        pd.read_csv(destination / "trust_support.csv")
        .query("pool == 'trust' and lead == 1")
        .set_index("group")
    )
    rows = []
    for pool, group, sites in groups(roster, cy):
        if pool != "trust":
            continue
        complete = np.isfinite(cy[:, :, sites]).all(axis=(1, 2))
        scored = np.flatnonzero(np.isfinite(ty[:, :, sites]).all(axis=(1, 2)))
        if (complete.sum(), len(scored)) != (
            support.loc[group, "calibration_days"],
            support.loc[group, "test_days"],
        ):
            raise ValueError("Measured day support differs from the joint forecast")
        if complete.sum() < 8 or not len(scored):
            continue
        clock, peak = measured_peaks(cy[complete][:, :, sites])
        target_clock, target_peak = measured_peaks(ty[scored][:, :, sites])
        for i, d in enumerate(scored):
            same = ctype[complete] == ttype[d]
            for name in ("historical_all_days", "historical_day_type"):
                stratify = name == "historical_day_type" and same.sum() >= 8
                keep = same if stratify else np.ones(len(clock), dtype=bool)
                hours = np.sort(clock[keep])
                actual = target_peak[i]
                scalar = _scalar_scores(peak[keep], actual, "peak")
                rows.append(
                    dict(
                        group=group,
                        day=tdates[d],
                        reference=name,
                        donors=len(hours),
                        fallback=(name == "historical_day_type" and not stratify),
                        peak_actual_kwh=actual,
                        site_scale_sum_kwh=scales[group],
                        sites=len(sites),
                        peak_timing_mae_h=abs(hours[(len(hours) - 1) // 2] - target_clock[i]),
                        peak_timing_crps_h=_empirical_crps(hours, target_clock[i]),
                        peak_ncrps=100 * scalar["peak_crps_kwh"] / scales[group],
                        **{
                            k: scalar[k]
                            for k in ("peak_crps_kwh", "peak_coverage80", "peak_width80_kwh")
                        },
                    )
                )
    references = pd.DataFrame(rows)
    results = []
    for name, reference in references.groupby("reference"):
        for h, chronos in joint.groupby("lead"):
            diff = paired(
                chronos, reference, METRICS, ["peak_actual_kwh", "site_scale_sum_kwh", "sites"]
            )
            if len(diff) != len(reference) or len(diff) != len(chronos):
                raise ValueError("Reference must cover precisely the complete forecast trust-days")
            anchor = pd.Timestamp(DATES[study][4])
            result = intervals(diff, anchor, 14, True, "all_dates_14d")
            # Individual model coverage levels are percentages. Their differences are percentage points.
            for label, frame in [("chronos_score", chronos), ("reference_score", reference)]:
                means = frame.groupby("group")[METRICS].mean().mean()
                means["peak_coverage80"] *= 100
                result[label] = result.metric.map(means)
            if not np.allclose(result.chronos_score - result.reference_score, result.change):
                raise ValueError("Equal-trust changes do not reconcile to scores")
            results.append(
                result.assign(
                    study=study,
                    lead=h,
                    model="chronos2_load",
                    method="empirical",
                    reference=name,
                    weighting="equal_trust",
                    cutoff_utc=cutoff.tz_convert("UTC").isoformat(),
                    donor_min=reference.donors.min(),
                    donor_max=reference.donors.max(),
                    donor_median=reference.donors.median(),
                    fallback_trust_days=reference.fallback.sum(),
                )
            )
    target = destination / "trust_peak_reference.csv"
    temp = target.with_suffix(".tmp")
    pd.concat(results, ignore_index=True).to_csv(temp, index=False)
    temp.replace(target)


if __name__ == "__main__":
    for cohort in sys.argv[1:] or DATES:
        run(cohort)
