"""Numbers behind Figure 6 for the text: writes ``fig6_numbers.csv`` (no plot).

One row for each number: panel, quantity, value, 95% interval where one exists, unit, sample and
source. Rows marked "frozen" are read from archived result files as they are; rows marked
"computed here" are derived in this script from archived forecasts, readings or site-day tables.
Intervals are from 3,999 draws of whole trusts unless the row says otherwise. No site, trust or
postcode is written.
"""

import json
import sys

import _fig6 as F
import _paper as P
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PLANT, ESTATE = P.DRIVERS / "plant", P.DRIVERS / "estate"
ROWS = []


def add(panel, quantity, value, lo=None, hi=None, unit="", sample="", source=""):
    ROWS.append(
        dict(
            panel=panel,
            quantity=quantity,
            value=value,
            lower=lo,
            upper=hi,
            unit=unit,
            sample=sample,
            source=source,
        )
    )


def steps():
    """Panels a to c: step statistics and forecast errors around CHP steps."""
    block = json.loads((PLANT / "summary.json").read_text())["h2_steps"]
    rule, relative, fc = block["absolute_rule"], block["relative_rule"], block["forecast"]
    src = "frozen: drivers/plant/summary.json (h2_steps)"
    record = "17 CHP sites with a plausible capacity of 100 kW or more, Dec 2022 to May 2026"
    add("a", "steps detected", rule["events"], unit="steps", sample=record, source=src)
    add("a", "sites with a step", rule["sites_with_events"], unit="of 17 sites", source=src)
    add("a", "step rate", rule["events_per_site_year"], unit="steps per site-year", source=src)
    add("a", "median step duration", rule["median_days"], unit="days", source=src)
    share = 100 * rule["share_7_days_or_more"]
    add("a", "steps of 7 days or more", share, unit="% of steps", source=src)
    add(
        "a",
        "median step size (quartiles in the interval columns, not a 95% interval)",
        100 * rule["median_step_to_capacity"],
        100 * rule["q25_step_to_capacity"],
        100 * rule["q75_step_to_capacity"],
        unit="% of the plant's electrical capacity",
        sample="249 steps; mean rise above the plant-on level, weekday pattern removed",
        source=src,
    )
    for key, name in (("chp_rate", "CHP sites"), ("non_chp_rate", "sites without CHP")):
        add(
            "a",
            f"step rate with the relative rule (25% above the level), {name}",
            *relative[key][:3],
            unit="steps per site-year",
            sample=f"{relative['chp_sites']} CHP and {relative['non_chp_sites']} other sites",
            source=src,
        )
    add("a", "rate ratio, CHP over other sites", *relative["rate_ratio"][:3], source=src)

    events = pd.read_csv(PLANT / "h2_step_events.csv", parse_dates=["start", "end"])
    events = events[events.rule.eq("absolute")]

    # intervals for the rate, size and duration of the steps: whole trusts of the 17 CHP sites
    plant_dir = str(P.ROOT / "code/scripts/drivers/plant")
    sys.path.insert(0, plant_dir)
    import common as plant
    import h2_chp_steps as detector

    daily, _, _ = plant.daily_panel()
    known = plant.classification()
    capacity = known.loc[known.plausible.fillna(False).astype(bool), "chp_elec_kw"]
    capacity = capacity[capacity >= 100]
    days_read = detector.adjusted(daily[daily.site_code.isin(capacity.index)])
    per_site = pd.DataFrame({"years": days_read.groupby("site_code").date.nunique() / 365.25})
    per_site["events"] = events.groupby("site_code").size().reindex(per_site.index).fillna(0)
    per_site["trust"] = per_site.index.map(plant.trust_of())
    steps_ = events.assign(trust=events.site_code.map(plant.trust_of()))
    sys.path.remove(plant_dir)  # the estate scripts have their own module called common
    for name in ("common", "h2_chp_steps"):
        sys.modules.pop(name, None)
    assert len(per_site) == rule["sites"] and per_site.trust.notna().all()
    src = "computed here from drivers/plant/h2_step_events.csv and the daily panel"
    trusts = f"{len(per_site)} sites in {per_site.trust.nunique()} trusts"
    value, lo, hi, _ = F.trust_interval(per_site, lambda f: f.events.sum() / f.years.sum())
    assert np.isclose(value, rule["events_per_site_year"])
    add("a", "step rate, with interval", value, lo, hi, unit="steps per site-year",
        sample=f"{trusts}, {per_site.years.sum():.1f} site-years", source=src)  # fmt: skip
    for name, unit, stat in (
        ("median step size", "% of the plant's electrical capacity",
         lambda f: 100 * f.step_to_capacity.median()),
        ("mean step duration", "days", lambda f: f.days.mean()),
        ("steps of 7 days or more", "% of steps", lambda f: 100 * f.days.ge(7).mean()),
        ("steps of 2 days", "% of steps", lambda f: 100 * f.days.eq(2).mean()),
    ):  # fmt: skip
        value, lo, hi, _ = F.trust_interval(steps_, stat)
        add("a", f"{name}, with interval", value, lo, hi, unit=unit,
            sample=f"{len(steps_)} steps; {trusts}", source=src)  # fmt: skip
    example = pd.read_csv(PLANT / "h2_step_example_daily.csv", parse_dates=["date"])
    first = example.loc[example.in_step, "date"]
    own = events[
        events.site_code.isin(
            events.loc[
                events.start.eq(first.min())
                & events.end.eq(first.max())
                & np.isclose(events.chp_elec_kw, example.capacity_kw.iloc[0]),
                "site_code",
            ]
        )
    ]
    src = "computed here from drivers/plant/h2_step_events.csv"
    add("a", "steps at the example site, whole record", len(own), unit="steps", source=src)
    year = own[own.start.between(*P.TEST)]
    add("a", "steps at the example site, test year (shaded)", len(year), unit="steps", source=src)
    add(
        "a",
        "size of the example step (26 to 27 July 2025)",
        100 * own.loc[own.start.eq(first.min()), "step_to_capacity"].iloc[0],
        unit="% of the plant's electrical capacity",
        sample="mean rise above the plant-on level, weekday pattern removed",
        source=src,
    )

    day = pd.read_csv(PLANT / "h2_step_example_day.csv")
    miss = 100 * (day.reading_kw - day.median_kw).sum() / day.reading_kw.sum()
    inside = 100 * day.reading_kw.between(day.q10_kw, day.q90_kw).mean()
    src = "computed here from drivers/plant/h2_step_example_day.csv"
    add("b", "error on the example day, 1 day ahead", miss, unit="% of the day's import",
        sample="48 scored half-hours; reading minus median forecast", source=src)  # fmt: skip
    add("b", "readings inside the 10th to 90th percentile", inside, unit="% of 48 half-hours",
        source=src)  # fmt: skip

    table = pd.read_csv(PLANT / "h2_step_forecast_summary.csv")
    for row in table.itertuples():
        add(
            "c",
            f"mean error, {row._2}, {row.lead} day(s) ahead",
            row.mean,
            row.lo,
            row.hi,
            unit="% of the day's import",
            sample=f"{row.site_days} site-days at {row.sites} sites",
            source="frozen: drivers/plant/h2_step_forecast_summary.csv",
        )
    src = "frozen: drivers/plant/summary.json (h2_steps.forecast)"
    names = {
        "early_minus_late": "days 1-2 minus day 3 or later, leads 1 and 2 pooled",
        "early_minus_late_lead1": "days 1-2 minus day 3 or later, 1 day ahead",
        "early_minus_late_lead2": "days 1-2 minus day 3 or later, 2 days ahead",
        "early_minus_none": "days 1-2 minus no step, leads 1 and 2 pooled",
    }
    for key, name in names.items():
        add("c", f"error difference, {name}", *fc[key][:3], unit="% points", source=src)
    for key, name in (
        ("cover80_no_step", "no step"),
        ("cover80_days_1_2", "days 1-2"),
        ("cover80_day_3_or_later", "day 3 or later"),
    ):
        value, lo, hi = (100 * v for v in fc[key][:3])
        add("c", f"coverage of the 80% interval, {name}, leads 1 and 2 pooled", value, lo, hi,
            unit="% of half-hours (mean over site-days)", source=src)  # fmt: skip
    for lead in (1, 2):
        part = fc[f"error_share_lead{lead}"]
        add(
            "c",
            f"share of the absolute error at CHP sites on days 1-2, {lead} day(s) ahead",
            100 * part["chp_sites_error_share_days_1_2"],
            unit="% of the summed absolute error in kWh at the 11 CHP sites",
            sample=f"{100 * part['chp_sites_row_share_days_1_2']:.1f}% of their scored half-hours",
            source=src,
        )
        add(
            "c",
            f"share of the absolute error of all 77 sites at CHP sites, {lead} day(s) ahead",
            100 * part["panel_error_share_chp_sites"],
            unit="% of the summed absolute error in kWh (pooled over sites)",
            source=src,
        )

    # coverage and error by lead: computed here with the archived draws (same seed and trusts)
    days = pd.read_csv(PLANT / "h2_step_forecast.csv")
    days["trust"] = days.site.map(P.site_table().set_index("site_code").trust)
    assert days.trust.notna().all()
    src = "computed here from drivers/plant/h2_step_forecast.csv"

    def mean_of(stage, column):
        def stat(frame):
            values = frame.loc[frame.stage.eq(stage), column]
            return values.mean() if len(values) else np.nan

        return stat

    check = F.trust_interval(days, mean_of("days 1-2", "cover80"), seed=20261209)
    assert np.allclose(check[:3], fc["cover80_days_1_2"][:3]), "archived interval not reproduced"
    for lead in (1, 2):
        part = days[days.lead.eq(lead)]
        for stage in ("no step", "days 1-2", "day 3 or later", "day after"):
            n = int(part.stage.eq(stage).sum())
            value, lo, hi, _ = F.trust_interval(part, mean_of(stage, "cover80"), seed=20261209)
            add("c", f"coverage of the 80% interval, {stage}, {lead} day(s) ahead", 100 * value,
                100 * lo, 100 * hi, unit="% of half-hours (mean over site-days)",
                sample=f"{n} site-days", source=src)  # fmt: skip
            value, lo, hi, _ = F.trust_interval(part, mean_of(stage, "abs_pct"), seed=20261209)
            add("c", f"mean absolute daily error, {stage}, {lead} day(s) ahead", value, lo, hi,
                unit="% of the day's import", sample=f"{n} site-days", source=src)  # fmt: skip
    # what the forecast had seen: import in the six hours before the issue against the step day
    from design import load

    _, keys, arrays = load("main")
    keys = keys[keys.split.eq("test")].set_index(["site", "day"])
    firsts = days[days.lead.eq(1) & days.day_in_step.eq(1)]
    for lead in (1, 2):
        ratios = []
        for case in firsts.itertuples():
            row = keys.loc[(case.site, pd.Timestamp(case.day))]
            last = row["last"] - 48 * (lead - 1)  # last reading used at this lead
            before = np.nanmean(arrays["y"][last - 11 : last + 1, row["j"]])
            target = np.nanmean(arrays["y"][row["first"] : row["first"] + row["n"], row["j"]])
            ratios.append(100 * before / target)
        add("b", f"import in the 6 hours before the issue, {lead} day(s) ahead: median over the "
            "scored first step days (lowest and highest in the interval columns)",
            float(np.median(ratios)), min(ratios), max(ratios),
            unit="% of the mean import on the first step day",
            sample=f"{len(ratios)} first step days; {sum(r >= 50 for r in ratios)} at 50% or more",
            source="computed here: benchmark panel and issue table")  # fmt: skip
    labelled = days[days.stage.ne("no step")].site.nunique()
    add("c", "CHP sites in the forecast panel with a labelled step day", labelled,
        unit="of 11 sites (8 have the capacity that the rule needs)", source=src)  # fmt: skip


def shifts():
    """Panel d: level shifts and how fast the forecasts take them up."""
    bins = pd.read_csv(ESTATE / "h4_bins.csv")
    leads = pd.read_csv(ESTATE / "h4_leads_bins.csv")
    summary = json.loads((ESTATE / "h4_summary.json").read_text())
    names = {"Large": "Chronos-3 Large", "Tree": "LightGBM, meter and calendar"}
    sets = {"test year": "all 105 shifts", "test year, persistent shifts": "60 persistent shifts"}
    for subset, label in sets.items():
        for row in bins[bins.set.eq(subset) & bins.model.isin(names)].itertuples():
            add(
                "d",
                f"shift not yet in the forecast, {names[row.model]}, 1 day ahead, "
                f"days {row.from_day} to {row.to_day}, {label}",
                100 * row.unabsorbed,
                100 * row.unabsorbed_lo,
                100 * row.unabsorbed_hi,
                unit="% of the shift",
                sample=f"{row.breaks} shifts in {row.trusts} trusts",
                source="frozen: drivers/estate/h4_bins.csv",
            )
    for row in leads.itertuples():
        lead = int(row.model[-2:])
        add(
            "d",
            f"shift not yet in the forecast, Chronos-3 Large, {lead} day(s) ahead, "
            f"days {row.from_day} to {row.to_day}, all 105 shifts (days scored at every lead)",
            100 * row.unabsorbed,
            100 * row.unabsorbed_lo,
            100 * row.unabsorbed_hi,
            unit="% of the shift",
            sample=f"{row.breaks} shifts in {row.trusts} trusts",
            source="frozen: drivers/estate/h4_leads_bins.csv",
        )
    # persistent shifts at each lead: the archived measure on the archived site-days
    sys.path.insert(0, str(P.ROOT / "code/scripts/drivers/estate"))
    import h4_recovery as h4

    site_days = pd.read_parquet(ESTATE / "h4_leads_site_days.parquet")
    breaks = pd.read_csv(ESTATE / "breaks.csv", parse_dates=["date"])
    breaks = breaks[
        breaks.abs_change_pct.ge(h4.MIN_STEP) & breaks.site_code.isin(site_days.site_code)
    ]
    events = h4.events(breaks, site_days, h4.TEST)
    models = {f"Large_d{lead:02d}": lead for lead in (1, 2, 3, 7, 14)}
    again = h4.bin_table(events, h4.BINS_TEST, models)
    assert np.allclose(again.unabsorbed_lo, leads.unabsorbed_lo), "archived bins not reproduced"
    for row in h4.bin_table(events[events.kind.eq("shift")], h4.BINS_TEST, models).itertuples():
        add(
            "d",
            f"shift not yet in the forecast, Chronos-3 Large, {models[row.model]} day(s) ahead, "
            f"days {row.from_day} to {row.to_day}, persistent shifts only",
            100 * row.unabsorbed,
            100 * row.unabsorbed_lo,
            100 * row.unabsorbed_hi,
            unit="% of the shift",
            sample=f"{row.breaks} shifts in {row.trusts} trusts",
            source="computed here: drivers/estate/h4_leads_site_days.parquet, breaks.csv",
        )
    one = events.drop_duplicates("break_id")
    src = "computed here from drivers/estate/h4_events.parquet and breaks.csv"
    add("d", "shifts in the test", len(one), unit="shifts", source=src,
        sample=f"{one.site_code.nunique()} sites in {one.trust_code.nunique()} trusts; kinds: "
        f"{one.kind.value_counts().to_dict()}")  # fmt: skip
    size = one.step_pct
    add("d", "median size of a shift (quartiles in the interval columns)", size.median(),
        size.quantile(0.25), size.quantile(0.75), unit="% of the level before", source=src)  # fmt: skip
    for key, (name, where) in {
        "error_share_14d_test": ("test year, 1 day ahead", summary["error_share_14d_test"]),
        "error_share_14d": ("whole record, daily forecasts", summary["error_share_14d"]),
    }.items():
        for model, part in where.items():
            add(
                "d",
                f"excess absolute error in the 14 days after shifts, {model}, {name}",
                part["excess_share_pct"],
                unit="% of the model's summed absolute daily error (% points over site-days)",
                sample=f"{part['site_days_after_breaks']} site-days = "
                f"{part['share_site_days_pct']:.1f}% of site-days, holding "
                f"{part['share_abs_error_pct']:.1f}% of the error",
                source=f"frozen: drivers/estate/h4_summary.json ({key})",
            )


def sites():
    """Panels e and f: scores of the 77 sites, by site use and plant, and what predicts them."""
    table = F.sites(lead=1)
    src = "computed here: chronos3/native/d01/large_c32768.npz with SitePanel"
    score = table.ncrps
    add("e", "mean site-scaled CRPS, 77 sites (equals the scorecard)", score.mean(), unit="%",
        sample=f"{int(table.readings.sum())} readings; {table.readings.min()} to "
        f"{table.readings.max()} for each site", source=src)  # fmt: skip
    add("e", "median site (quartiles in the interval columns)", score.median(),
        score.quantile(0.25), score.quantile(0.75), unit="%", source=src)  # fmt: skip
    add("e", "best and worst site (in the interval columns)", np.nan, score.min(), score.max(),
        unit="%", source=src)  # fmt: skip

    def group_mean(mask_of):
        def stat(frame):
            values = frame.loc[mask_of(frame), "ncrps"]
            return values.mean() if len(values) else np.nan

        return stat

    def difference(first, second):
        def stat(frame):
            a, b = frame.loc[first(frame), "ncrps"], frame.loc[second(frame), "ncrps"]
            return a.mean() - b.mean() if len(a) and len(b) else np.nan

        return stat

    for use in P.USE_ORDER:
        part = table[table.use.eq(use)]
        value, lo, hi, skipped = F.trust_interval(table, group_mean(lambda f, u=use: f.use.eq(u)))
        add("e", f"mean site-scaled CRPS, {use}", value, lo, hi, unit="%", source=src,
            sample=f"{len(part)} sites ({int(part.chp.sum())} with CHP) in {part.trust.nunique()} "
            f"trusts; {skipped} draws without such a site skipped")  # fmt: skip
    for chp in (False, True):
        part = table[table.chp.eq(chp)]
        value, lo, hi, _ = F.trust_interval(table, group_mean(lambda f, c=chp: f.chp.eq(c)))
        add("e", f"mean site-scaled CRPS, {F.PLANT_NAMES[chp]}", value, lo, hi, unit="%",
            sample=f"{len(part)} sites in {part.trust.nunique()} trusts", source=src)  # fmt: skip
    value, lo, hi, _ = F.trust_interval(table, difference(lambda f: f.chp, lambda f: ~f.chp))
    add("e", "CHP minus no CHP", value, lo, hi, unit="% points", source=src)
    acute = table[table.use.eq("acute inpatient")]
    for chp in (False, True):
        part = acute.loc[acute.chp.eq(chp), "ncrps"]
        add("e", f"mean site-scaled CRPS, acute inpatient, {F.PLANT_NAMES[chp]} (lowest and "
            "highest site in the interval columns)", part.mean(), part.min(), part.max(),
            unit="%", sample=f"{len(part)} sites; too few for an interval", source=src)  # fmt: skip
    value, lo, hi, _ = F.trust_interval(
        table,
        difference(
            lambda f: f.use.eq("non-inpatient") & ~f.chp,
            lambda f: f.use.ne("non-inpatient") & ~f.chp,
        ),
    )
    add("e", "non-inpatient minus all other uses, sites without CHP", value, lo, hi,
        unit="% points", source=src)  # fmt: skip

    src = "computed here: scores as panel e; descriptors from the training readings (_fig6.py)"
    for column, name in (
        ("week_change_pct", "week-to-week change (plotted)"),
        ("weekend_drop_pct", "weekend drop"),
        ("mean_kw", "mean import of the site"),
    ):
        for label, part in (("77 sites", table), ("66 sites without CHP", table[~table.chp])):
            value, lo, hi, _ = F.trust_interval(part, F.rank_correlation(column))
            add("f", f"rank correlation of the score with the {name}", value, lo, hi,
                unit="Spearman's rho", sample=label, source=src)  # fmt: skip
    value, lo, hi, _ = F.trust_interval(table, F.rank_correlation("week_change_mean_pct"))
    add("f", "rank correlation of the score with the week-to-week change, mean in place of the "
        "median (check)", value, lo, hi, unit="Spearman's rho", sample="77 sites", source=src)  # fmt: skip
    later = F.sites(lead=7)
    for column, name in (("week_change_pct", "week-to-week change"),
                         ("weekend_drop_pct", "weekend drop")):  # fmt: skip
        value, lo, hi, _ = F.trust_interval(later, F.rank_correlation(column))
        add("f", f"rank correlation of the score 7 days ahead with the {name} (check)", value, lo,
            hi, unit="Spearman's rho", sample="77 sites", source=src.replace("panel e", "d07"))  # fmt: skip
    for chp in (False, True):
        value, lo, hi, _ = F.trust_interval(later, group_mean(lambda f, c=chp: f.chp.eq(c)))
        add("e", f"mean site-scaled CRPS 7 days ahead, {F.PLANT_NAMES[chp]} (check)", value, lo,
            hi, unit="%", source="computed here: chronos3/native/d07/large_c32768.npz")  # fmt: skip
    value, lo, hi, _ = F.trust_interval(table, F.rank_correlation("week_change_pct", "mean_kw"))
    add("f", "rank correlation of the week-to-week change with the mean import", value, lo, hi,
        unit="Spearman's rho", sample="77 sites", source=src)  # fmt: skip

    def partial(frame):
        ranks = {c: rankdata(frame[c]) for c in ("week_change_pct", "ncrps", "mean_kw")}
        rest = [
            ranks[c] - np.polyval(np.polyfit(ranks["mean_kw"], ranks[c], 1), ranks["mean_kw"])
            for c in ("week_change_pct", "ncrps")
        ]
        return np.corrcoef(*rest)[0, 1]

    value, lo, hi, _ = F.trust_interval(table, partial)
    add("f", "partial rank correlation of the score with the week-to-week change, mean import "
        "held fixed", value, lo, hi, unit="Spearman's rho", sample="77 sites", source=src)  # fmt: skip
    for column, name in (("week_change_pct", "week-to-week change"),
                         ("weekend_drop_pct", "weekend drop")):  # fmt: skip
        values = table[column]
        add("f", f"median {name} (quartiles in the interval columns)", values.median(),
            values.quantile(0.25), values.quantile(0.75), unit="%",
            sample=f"range {values.min():.1f} to {values.max():.1f}", source=src)  # fmt: skip
    for chp in (False, True):
        add("f", f"median week-to-week change, {F.PLANT_NAMES[chp]}",
            table.loc[table.chp.eq(chp), "week_change_pct"].median(), unit="%", source=src)  # fmt: skip
    deep = table.weekend_drop_pct.ge(50)
    value, lo, hi, _ = F.trust_interval(
        table, difference(lambda f: f.weekend_drop_pct.ge(50), lambda f: f.weekend_drop_pct.lt(50))
    )
    add("f", "sites with a weekend drop of 50% or more minus the others", value, lo, hi,
        unit="% points of site-scaled CRPS", sample=f"{int(deep.sum())} against "
        f"{int((~deep).sum())} sites", source=src)  # fmt: skip


def main():
    steps()
    shifts()
    sites()
    out = pd.DataFrame(ROWS)
    for column in ("value", "lower", "upper"):
        out[column] = pd.to_numeric(out[column]).round(3)
    out.to_csv(P.FIG / "fig6_numbers.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_colwidth", 95):  # fmt: skip
        print(out[["panel", "quantity", "value", "lower", "upper", "unit"]].to_string(index=False))
    print("data ", P.FIG / "fig6_numbers.csv")


if __name__ == "__main__":
    main()
