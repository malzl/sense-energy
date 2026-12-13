"""Export the plotted numerical data for Supplementary Figures 2–4 from the forecast archives."""

from datetime import timedelta

import numpy as np
import pandas as pd
from make_calendar_errors import AFTER, BANK, ORDINARY, SITE_QUERY
from make_methods import DENSE, HERE, MAIN, example


def points(figure, panel, x, x_units, series, value, units, **metadata):
    """Make long-format figure data, accepting vector or scalar ordinates."""
    return pd.DataFrame(
        dict(
            figure=figure,
            panel=panel,
            x=np.atleast_1d(x),
            x_units=x_units,
            series=series,
            value=np.asarray(value),
            units=units,
            **metadata,
        )
    )


def design_data():
    day, control, calendar, time, past, issue, target, predictions, sites = example()
    x_units = f"days from local midnight on {day.date()}"
    units = "% of site mean import over the preceding 672 half-hours"
    hours = np.arange(len(target)) / 2
    pieces = [
        points("S2", "a", time, x_units, "Metered history", past, units, n_sites=sites),
        points("S2", "a", hours / 24, x_units, "Metered target", target, units, n_sites=sites),
        points("S2", "a", issue, x_units, "Forecast issued", 1, "indicator"),
        points("S2", "b", hours, "local hour", "Metered target", target, units, n_sites=sites),
    ]
    models = ["Chronos-2", "Calendar LightGBM", "Equal-weight forecast"]
    for label, q in zip(models, predictions, strict=True):
        assert np.all(q[:, 0] <= q[:, 1]) and np.all(q[:, 1] <= q[:, 2])
        pieces.append(
            points(
                "S2",
                "b",
                hours,
                "local hour",
                label,
                q[:, 1],
                units,
                lower=q[:, 0],
                upper=q[:, 2],
                endpoints="means of site Q10 and Q90",
                n_sites=sites,
            )
        )

    window = calendar.loc[
        min(day, control) - timedelta(days=7) : max(day, control) + timedelta(days=2)
    ]
    dates = window.index.strftime("%Y-%m-%d")
    for label, selected in [
        ("Scheduled benchmark", window.original_scheduled.astype(int)),
        ("Day-ahead replay", np.ones(len(dates), dtype=int)),
    ]:
        pieces.append(
            points("S2", "c", dates, "local date", label, selected, "date included (0/1)")
        )
    for date, label in [(day, "Matched bank holiday"), (control, "Matched ordinary day")]:
        pieces.append(
            points("S2", "c", str(date.date()), "local date", label, 1, "date included (0/1)")
        )
    return pieces


def paired_differences(dates, metric, summary):
    """Independently recover the plotted contrasts and episode-deletion endpoints."""
    difference = dates[f"{metric}_event"] - dates[f"{metric}_normal"]
    deleted = [difference[dates.episode.ne(ep)].mean() for ep in dates.episode.unique()]
    actual = [difference.mean(), min(deleted), max(deleted)]
    expected = [
        summary.difference,
        summary.leave_one_episode_out_min,
        summary.leave_one_episode_out_max,
    ]
    assert len(dates) == summary.dates and dates.episode.nunique() == summary.episodes
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
    return actual


def skill_data():
    score = pd.read_csv(MAIN / "horizons/site_scores.csv").query("group == 'scheduled'")
    pair = pd.read_csv(MAIN / "engineering/stack_scores.csv").query("model == 'fixed_pair'")
    models = {
        "seasonal_sarima": "Seasonal ARIMA",
        "seasonal_ema": "Seasonal exponential average",
        "chronos2_load": "Chronos-2, load",
        "t0gamma_load": "T0-gamma, load",
        "lgb_q_calendar": "LightGBM, calendar",
        "fixed_pair": "Equal-weight combination",
    }
    pieces = []
    for model, label in models.items():
        data = pair if model == "fixed_pair" else score
        data = data[data.model.eq(model)].sort_values("lead")
        assert data.lead.tolist() == [1, 2, 3, 7, 14] and data.rows.eq(239703).all()
        pieces.append(
            points(
                "S3",
                "a",
                data.lead,
                "lead (days)",
                label,
                data.site_ncrps,
                "site-normalised CRPS (%)",
                n_sites=data.sites.to_numpy(),
                n_dates=data.dates.to_numpy(),
            )
        )
    dense = pd.read_csv(DENSE / "dense_scores.csv").query("dimension == 'calendar_kind'")
    for model, label in [("chronos2_load_common13", "Chronos-2"), ("lgb_q_calendar", "LightGBM")]:
        data = dense[dense.model.eq(model)].set_index("group").loc[[ORDINARY, BANK]]
        pieces.append(
            points(
                "S3",
                "b",
                data.index,
                "calendar class",
                label,
                data.site_ncrps,
                "site-normalised CRPS (%)",
                n_sites=data.sites.to_numpy(),
                n_dates=data.dates.to_numpy(),
            )
        )
    selection = "model == 'chronos2_load' and family == 'calendar'"
    summary = pd.read_csv(DENSE / "matched_calendar_complete_d1_summary.csv").query(selection)
    dates = pd.read_csv(DENSE / "matched_calendar_complete_d1_dates.csv").query(selection)
    for group in ["1–3 days before", BANK, "1–3 days after"]:
        subset = dates[dates.group.eq(group) & dates.status.eq("scored")]
        for metric, label in [("observed_pct", "Observed"), ("forecast_pct", "Chronos-2")]:
            row = summary[summary.group.eq(group) & summary.metric.eq(metric)].iloc[0]
            change, low, high = paired_differences(subset, metric, row)
            pieces.append(
                points(
                    "S3",
                    "c",
                    group,
                    "calendar window",
                    label,
                    change,
                    "difference (% of site training mean import)",
                    lower=low,
                    upper=high,
                    endpoints="leave-one-episode-out range",
                    n_dates=row.dates,
                    n_episodes=row.episodes,
                )
            )
    return pieces


def error_data():
    hourly = pd.read_csv(DENSE / "dense_hourly.csv").query(SITE_QUERY)
    sites = pd.read_csv(DENSE / "dense_sites.csv").query(SITE_QUERY)
    pieces = []
    groups = {BANK: "Bank holiday", AFTER: "Working day after", ORDINARY: "Ordinary day"}
    for group, label in groups.items():
        data = hourly[hourly.group.eq(group)].sort_values("local_hour")
        assert data.local_hour.tolist() == list(range(24))
        pieces.append(
            points(
                "S4",
                "a",
                data.local_hour,
                "local hour",
                label,
                data.site_bias,
                "mean site bias (%)",
                n_sites=data.sites.to_numpy(),
            )
        )

    roster = pd.read_csv(MAIN / "roster.csv", usecols=["site", "inpatient"])
    sites = sites.merge(roster, on="site", validate="many_to_one")
    for group in [BANK, AFTER]:
        data = sites[sites.group.eq(group)].sort_values("site_bias")
        assert data.site.is_unique and len(data) == 77
        # The ranks are generated separately for each distribution and cannot link a site's
        # observations across days. Only its plotted inpatient marker class is included.
        pieces.append(
            points(
                "S4",
                "b",
                np.arange(1, len(data) + 1),
                "rank within calendar class",
                groups[group],
                data.site_bias,
                "site bias (%)",
                stratum=np.where(data.inpatient, "Inpatient", "Other clinical site"),
            )
        )
        pieces.append(
            points(
                "S4",
                "b",
                "all sites",
                "summary",
                groups[group] + " median",
                data.site_bias.median(),
                "site bias (%)",
                n_sites=len(data),
            )
        )

    selection = "study == 'main' and family == 'calendar' and arm == 'load' and group == @BANK"
    pairs = pd.read_csv(DENSE / "dense_trust_paired_dates.csv").query(selection).sort_values("day")
    summary = pd.read_csv(DENSE / "dense_trust_paired_summary.csv").query(selection)
    row = summary[summary.metric.eq("peak_coverage80_pct")].iloc[0]
    assert (
        pairs.day.is_unique
        and pairs.control.is_unique
        and pairs.trusts.sum() == row.trust_date_pairs
    )
    paired_differences(pairs, "peak_coverage80_pct", row)
    for column, label, expected in [
        ("event", "Bank holiday", row.event),
        ("normal", "Matched ordinary day", row.ordinary),
    ]:
        coverage = pairs[f"peak_coverage80_pct_{column}"]
        np.testing.assert_allclose(coverage.mean(), expected)
        pieces.append(
            points(
                "S4",
                "c",
                pairs.day,
                "bank holiday in the pair",
                label,
                coverage,
                "trust peaks covered (%)",
                matched_ordinary_date=pairs.control.to_numpy(),
                n_trusts=pairs.trusts.to_numpy(),
            )
        )
        pieces.append(
            points(
                "S4",
                "c",
                "Date-pair mean",
                "summary",
                label,
                coverage.mean(),
                "trust peaks covered (%)",
                n_trusts=row.trusts,
                n_dates=row.dates,
                n_episodes=row.episodes,
            )
        )
    pieces.append(points("S4", "c", "all pairs", "reference", "Nominal coverage", 80, "%"))
    return pieces


def main():
    data = pd.concat(design_data() + skill_data() + error_data(), ignore_index=True)
    assert data.value.notna().all()
    assert not data.duplicated(["figure", "panel", "x", "series"]).any()
    assert data.groupby(["figure", "panel"]).ngroups == 9
    assert set(data.figure) == {"S2", "S3", "S4"}
    for column in ["n_sites", "n_dates", "n_trusts", "n_episodes"]:
        data[column] = data[column].astype("Int64")
    out = HERE.parent / "figure_source_data.csv"
    data.to_csv(out, index=False, float_format="%.10g")
    print(f"{len(data)} source points across Supplementary Figs. 2–4 written to {out.name}.")


if __name__ == "__main__":
    main()
