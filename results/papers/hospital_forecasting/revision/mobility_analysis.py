"""Forecast a hospital's weekend load profile from earlier footfall and meter profiles.

The same hospitals and targets are used for each feature comparison. Outputs contain
only aggregate results. Licensed venue and site identifiers stay with the source data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
REPORTS = PROJECT / "results/experiments/hospital_forecast"
sys.path.insert(0, str(PROJECT / "code/scripts/research_scope"))
from updated_mobility import source  # noqa: E402

from sense_energy.experiments.features import _holiday_set  # noqa: E402

HOURS = {"daytime": (8, 18), "overnight": (0, 6)}
WEEKS = 8
MIN_WEEKS = 4
ORIGIN = pd.Timestamp("2024-11-04")
SEED = 413


def week_table(daily):
    day = daily.index
    excluded = day.isin(pd.to_datetime(list(_holiday_set([2024, 2025, 2026])))) | (
        ((day.month == 12) & (day.day >= 24)) | ((day.month == 1) & (day.day <= 2))
    )
    x = daily.loc[~excluded]
    day = x.index
    week = day - pd.to_timedelta(day.weekday, unit="D")
    weekend = day.weekday >= 5
    weekday_group = x[~weekend].groupby(week[~weekend])
    weekend_group = x[weekend].groupby(week[weekend])
    denominator = weekday_group.mean().where(weekday_group.count() >= 3)
    numerator = weekend_group.mean().where(weekend_group.count() >= 1)
    return 100 * numerator.div(denominator.where(denominator > 0))


def weekly_profiles(roster):
    visits, _, _, crosswalk = source()
    visits = visits[crosswalk.loc[roster.index].to_numpy()].set_axis(roster.index, axis=1)
    with np.load(REPORTS / "mobility/panel.npz") as arrays:
        utc = pd.to_datetime(arrays["utc"], unit="ns", utc=True)
        meter = pd.DataFrame(
            arrays["y"], index=utc.tz_convert("Europe/London"), columns=roster.index
        )
    profile = {"visits": week_table(visits)}
    for label, (start, end) in HOURS.items():
        subset = meter.between_time(f"{start}:00", f"{end}:00", inclusive="left")
        grouped = subset.groupby(subset.index.tz_localize(None).normalize())
        # Preserve 5/7-hour clock-change nights when every actual interval is observed.
        complete_days = grouped.mean().where(grouped.count().eq(grouped.size(), axis=0))
        profile[label] = week_table(complete_days)
    return profile


def window(table, start, end):
    selected = table.loc[start : end - pd.Timedelta(1, unit="D")]
    required_weeks = max(MIN_WEEKS, ((end - start).days + 13) // 14)
    return selected.median().where(selected.count() >= required_weeks)


def frame_at(profile, roster, hour, origin, end=None):
    prev = origin - pd.Timedelta(7, unit="D")
    start = prev - pd.Timedelta(7 * WEEKS, unit="D")
    if end is None:
        end = origin + pd.Timedelta(7 * WEEKS, unit="D")
    return pd.DataFrame(
        {
            "trust": roster.organisation_name.str.strip(),
            "inpatient": roster.inpatient.astype(float),
            "visits": window(profile["visits"], start, prev),
            "meter": window(profile[hour], start, prev),
            "target": window(profile[hour], origin, end),
        }
    ).dropna()


def rank_correlation(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def bootstrap_indices(test):
    trusts = test.trust.unique()
    group = [np.flatnonzero(test.trust.eq(t)) for t in trusts]
    rng = np.random.default_rng(SEED)
    for choice in rng.integers(len(trusts), size=(1999, len(trusts))):
        yield np.concatenate([group[j] for j in choice])


def fit_then_test(train, test):
    comparisons = {
        "donor_mean": [],
        "clinical_type": ["inpatient"],
        "visits": ["visits"],
        "type_visits": ["inpatient", "visits"],
        "meter": ["meter"],
        "meter_visits": ["meter", "visits"],
    }
    out = test.copy()
    for name in comparisons:
        out["p_" + name] = np.nan
    for trust in test.trust.unique():
        held = test.trust.eq(trust)
        donor = train.loc[~train.trust.eq(trust)]
        # Equal donor-site contribution if a hospital is eligible in fewer historical blocks.
        counts = donor.groupby(level=0)["target"].transform("count")
        weights = 1 / counts
        for name, features in comparisons.items():
            if features:
                model = LinearRegression().fit(donor[features], donor.target, sample_weight=weights)
                pred = model.predict(test.loc[held, features])
            else:
                pred = np.average(donor.target, weights=weights)
            out.loc[held, "p_" + name] = pred
    return out


def summarize(test, sample, hour):
    assert test.index.is_unique
    draws = list(bootstrap_indices(test))
    data = test.target.to_numpy()
    common = dict(
        sample=sample,
        window=hour,
        sites=len(test),
        trusts=test.trust.nunique(),
        median_observed_retention=np.median(data),
    )
    rows = []
    for m, ref in [
        ("visits", "donor_mean"),
        ("type_visits", "clinical_type"),
        ("meter", "donor_mean"),
        ("meter_visits", "meter"),
    ]:
        new = abs(test["p_" + m].to_numpy() - data)
        base = abs(test["p_" + ref].to_numpy() - data)
        diff = new - base
        ci = np.quantile([diff[ix].mean() for ix in draws], [0.025, 0.975])
        rows.append(
            dict(
                **common,
                kind="paired_mae",
                model=m,
                reference=ref,
                estimate=diff.mean(),
                lower=ci[0],
                upper=ci[1],
                score=new.mean(),
                reference_score=base.mean(),
                improved_sites=int(np.sum(new < base)),
            )
        )
    for name in ["visits", "meter"]:
        x = test[name].to_numpy()
        rho = rank_correlation(x, data)
        ci = np.nanquantile([rank_correlation(x[ix], data[ix]) for ix in draws], [0.025, 0.975])
        rows.append(
            dict(
                **common,
                kind="rank_correlation",
                model=name,
                reference="",
                estimate=rho,
                lower=ci[0],
                upper=ci[1],
            )
        )
    return rows


def road_summary():
    """Extract the correctly matched and scored traffic ablations in the daily ridge replay."""
    root = REPORTS.parent / "updated_mobility"
    sources = {
        "meter, calendar and issued weather": ("fusion_lagged_visits_scores.csv", "m_traffic"),
        "meter, calendar, weather and lagged visits": (
            "fusion_lagged_visits_traffic_added_scores.csv",
            "m_combined",
        ),
    }
    rows = []
    for label, (filename, method) in sources.items():
        data = pd.read_csv(root / filename).set_index(["target", "method"])
        for target in ["daily_kwh", "peak_kw"]:
            base, with_traffic = data.loc[(target, "m_base")], data.loc[(target, method)]
            assert base.sites == with_traffic.sites == 20
            assert base.site_days == with_traffic.site_days == 3519
            assert np.isclose(with_traffic.nmae - base.nmae, with_traffic.delta_pp)
            rows.append(
                dict(
                    target=target,
                    reference=label,
                    added="historical road flow",
                    sites=int(base.sites),
                    site_days=int(base.site_days),
                    dates=int(base.days),
                    reference_nmae=base.nmae,
                    nmae=with_traffic.nmae,
                    change_pp=with_traffic.delta_pp,
                    lower=with_traffic.lo,
                    upper=with_traffic.hi,
                )
            )
    pd.DataFrame(rows).to_csv(HERE / "mobility_road_summary.csv", index=False)


def main():
    roster = pd.read_csv(REPORTS / "mobility/roster.csv").set_index("site")
    main_sites = pd.read_csv(REPORTS / "main/roster.csv").site
    profile = weekly_profiles(roster)
    # Three consecutive eight-week target blocks. The last label closes 21 October,
    # before the November replay; both input summaries end a full week before each target.
    origins = pd.date_range("2024-05-06", periods=3, freq="8W-MON")
    assert origins[-1] + pd.Timedelta(7 * (WEEKS + 1), unit="D") < ORIGIN
    rows = []
    targets = {}
    for name in HOURS:
        train = pd.concat([frame_at(profile, roster, name, origin) for origin in origins])
        test = frame_at(profile, roster, name, ORIGIN)
        for sample, frame in [
            ("Nov-Dec 2024", test),
            # Keep the predictor and parameters fixed and transport the *same* profile forecast.
            (
                "Jun 2025-May 2026",
                test.loc[test.index.intersection(main_sites)]
                .assign(
                    target=window(
                        profile[name], pd.Timestamp("2025-06-02"), pd.Timestamp("2026-05-04")
                    )
                )
                .dropna(),
            ),
        ]:
            scored = fit_then_test(train, frame)
            rows.extend(summarize(scored, sample, name))
            targets[sample, name] = frame[["trust", "target"]]
    for sample in sorted({key[0] for key in targets}):
        matched = (
            targets[sample, "daytime"]
            .rename(columns={"target": "daytime"})
            .join(targets[sample, "overnight"].target.rename("overnight"), how="inner")
        )
        differences = (matched.daytime - matched.overnight).to_numpy()
        ci = np.quantile(
            [np.median(differences[ix]) for ix in bootstrap_indices(matched)], [0.025, 0.975]
        )
        rows.append(
            dict(
                sample=sample,
                window="matched day and night",
                sites=len(matched),
                trusts=matched.trust.nunique(),
                kind="median_paired_retention",
                model="daytime",
                reference="overnight",
                estimate=np.median(differences),
                lower=ci[0],
                upper=ci[1],
                score=matched.daytime.median(),
                reference_score=matched.overnight.median(),
                improved_sites=(differences < 0).sum(),
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "mobility_profile_summary.csv", index=False)
    road_summary()


if __name__ == "__main__":
    main()
