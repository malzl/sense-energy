"""Coincident trust peaks for planned special-day / ordinary-date pairs at one-day lead.

Use the existing site-study date allocation and the native 21-level, 64-member joint trust
scenarios. Average over the same complete trusts on each side, then over matched dates.
"""

import numpy as np
import pandas as pd
from design import DATES, OUT, TZ
from special_day_matched import summarize_dates

METRICS = (
    "peak_actual_kwh",
    "peak_forecast_kwh",
    "peak_bias_kwh",
    "peak_actual_pct",
    "peak_forecast_pct",
    "peak_bias_pct",
    "peak_crps_kwh",
    "peak_ncrps",
    "peak_coverage80_pct",
    "peak_width80_kwh",
    "peak_timing_mae_h",
    "aggregate_ncrps",
    "aggregate_coverage80_pct",
)


def add_observations(study, days):
    """Recover actual and median forecast peaks, validating against the archived CRPS scale."""
    folder = OUT / study
    roster = pd.read_csv(folder / "roster.csv")
    members = roster.groupby("organisation_name").indices
    keys = pd.read_parquet(folder / "special_days" / "daily_issues.parquet")
    np.testing.assert_array_equal(keys.site.to_numpy(), roster.site.to_numpy()[keys.j])
    first = (
        keys.loc[keys.n.eq(48), ["day", "first"]]
        .drop_duplicates()
        .set_index("day", verify_integrity=True)["first"]
    )
    with np.load(folder / "panel.npz") as a:
        y = a["y"]
        local = (
            pd.to_datetime(a["utc"], unit="ns", utc=True)
            .tz_convert(TZ)
            .tz_localize(None)
            .normalize()
        )
    fitted = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scale = np.nanmean(y[fitted], axis=0, dtype="float64")
    truth = []
    for trust, f in days[["day", "trust", "sites"]].drop_duplicates().groupby("trust"):
        js = members[trust]
        if not (len(js) == f.sites).all():
            raise ValueError(f"{trust} roster size differs across paired days")
        pos = first.loc[f.day].to_numpy()[:, None] + np.arange(48)
        site_values = y[pos[:, :, None], js]
        if not np.isfinite(site_values).all():
            raise ValueError("Trust does not have complete half-hour observations")
        peak = site_values.sum(axis=2, dtype="float64").max(axis=1)
        truth.append(f.assign(peak_actual_kwh=peak, scale=scale[js].sum()))
    result = days.merge(pd.concat(truth), on=["day", "trust", "sites"], validate="many_to_one")
    np.testing.assert_allclose(
        result.peak_crps_kwh * 100 / result.scale, result.peak_ncrps, rtol=1e-8
    )
    result["peak_forecast_kwh"] = result.peak_actual_kwh + result.peak_bias_kwh
    for m in ("actual", "forecast", "bias"):
        result["peak_" + m + "_pct"] = 100 * result["peak_" + m + "_kwh"] / result.scale
    result["peak_coverage80_pct"] = 100 * result.peak_coverage80
    result["aggregate_coverage80_pct"] = 100 * result.aggregate_coverage80
    return result


def compare(study):
    dest = OUT / study / "special_days"
    pairs = pd.read_csv(
        dest / "matched_calendar_complete_d1_allocation.csv",
        parse_dates=["day", "control", "episode"],
    )
    support = pd.read_csv(dest / "matched_calendar_complete_d1_support.csv")
    days = pd.read_csv(dest / "dense_trust_days.csv", parse_dates=["day"])
    if (
        days.duplicated(["trust", "day", "arm"]).any()
        or not days.groupby(["trust", "day"]).arm.nunique().eq(3).all()
    ):
        raise ValueError("Every complete trust-day needs one forecast from each of three arms")
    days = add_observations(study, days)
    cols = ["trust", "day", "arm", "sites", *METRICS]
    keys = ["study", "family", "group", "day", "control", "episode", "other_family_nearby"]
    exposed = pairs.loc[pairs.status.eq("scored"), keys].merge(days[cols], on="day")
    t = exposed.merge(
        days[cols].rename(columns={"day": "control"}),
        on=["trust", "control", "arm", "sites"],
        suffixes=("_event", "_normal"),
        validate="many_to_one",
    )
    if t.empty:
        raise ValueError(f"{study} has no matched complete trust-days")
    arm_counts = t.groupby([*keys, "trust"]).arm.nunique()
    if not arm_counts.eq(3).all():
        raise ValueError("Matched trust support differs by forecast arm")
    all_metrics = [m + "_" + side for side in ("event", "normal") for m in METRICS]
    g = t.groupby([*keys, "arm"])
    dates = (
        g[all_metrics]
        .mean()
        .join(g.agg(trusts=("trust", "nunique"), sites=("sites", "sum")))
        .reset_index()
    )
    summaries = []
    for (family, group, arm), part in dates.groupby(["family", "group", "arm"]):
        membership = t[(t.family == family) & (t.group == group) & (t.arm == arm)]
        meta = dict(
            study=study,
            family=family,
            group=group,
            arm=arm,
            trusts=membership.trust.nunique(),
            trust_date_pairs=int(part.trusts.sum()),
            trusts_per_date_min=int(part.trusts.min()),
            trusts_per_date_max=int(part.trusts.max()),
        )
        summaries.extend(summarize_dates(meta, part, METRICS))
    pair_support = dates.loc[dates.arm.eq("load"), [*keys, "trusts", "sites"]].rename(
        columns={"sites": "paired_trust_sites"}
    )
    allocation = pairs.merge(pair_support, on=keys, how="left", validate="one_to_one").rename(
        columns={"sites": "site_study_sites", "status": "site_study_status"}
    )
    allocation[["trusts", "paired_trust_sites"]] = (
        allocation[["trusts", "paired_trust_sites"]].fillna(0).astype(int)
    )
    allocation["status"] = np.where(
        allocation.trusts.gt(0),
        "scored",
        np.where(
            allocation.site_study_status.eq("scored"),
            "no shared complete trust",
            allocation.site_study_status,
        ),
    )
    n_scored = (
        allocation.groupby(["family", "group"])
        .agg(
            trust_matched_dates=("trusts", lambda x: (x > 0).sum()),
            trust_date_pairs=("trusts", "sum"),
        )
        .reset_index()
    )
    support = support.rename(columns={"scored_dates": "site_matched_dates"}).merge(
        n_scored, on=["family", "group"], how="left", validate="one_to_one"
    )
    support[["trust_matched_dates", "trust_date_pairs"]] = (
        support[["trust_matched_dates", "trust_date_pairs"]].fillna(0).astype(int)
    )
    for name, result in [
        ("summary", pd.DataFrame(summaries)),
        ("dates", dates),
        ("support", support),
        ("allocation", allocation),
        ("trust_days", t),
    ]:
        path = dest / f"dense_trust_paired_{name}.csv"
        tmp = path.with_suffix(".tmp")
        result.to_csv(tmp, index=False)
        tmp.replace(path)


if __name__ == "__main__":
    for cohort in DATES:
        compare(cohort)
