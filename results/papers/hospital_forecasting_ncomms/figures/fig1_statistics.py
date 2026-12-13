"""Descriptive statistics behind Figure 1, for the text (no plot).

Everything is computed from the 77-site forecasting panel with local wall-clock time, on the
training period (1 June 2023 to 30 March 2025) unless a row says otherwise. Definitions are
those of ``_fig1.py``: ordinary weekday (Monday to Friday, not a bank holiday), complete day
(44 or more of 48 half-hours with an original reading), daily import (mean of the day's
readings). "Median site" rows give the median over the sites with the 25th and 75th percentile.

Levels in kW are corrected for the one site that holds the same meter twice (its level is
halved); every other row is scaled within the site and is unaffected.

Writes fig1_statistics.csv: quantity, value, q25, q75, unit, sample, definition.
"""

import _fig1 as F
import _paper as P
import numpy as np
import pandas as pd
from fig1c_weekly_profile import site_weeks
from fig1e_year_by_time import best_year

ROWS = []


def add(quantity, value, unit, sample, definition, q25=np.nan, q75=np.nan):
    ROWS.append(
        dict(
            quantity=quantity,
            value=value,
            q25=q25,
            q75=q75,
            unit=unit,
            sample=sample,
            definition=definition,
        )
    )


def add_sites(quantity, values, unit, definition, sample=None):
    """Median over sites with quartiles."""
    v = pd.Series(values).dropna()
    add(
        quantity,
        v.median(),
        unit,
        sample or f"{len(v)} sites",
        definition,
        v.quantile(0.25),
        v.quantile(0.75),
    )


def slot_time(slot):
    return f"{slot // 2:02d}:{30 * (slot % 2):02d}"


def main():
    y, sites = F.load()
    arr, dates = F.cube(y)
    days = F.day_table(dates)
    train = days.train.to_numpy()
    ordinary = train & days.ordinary.to_numpy()
    dow = days.dow.to_numpy()
    holiday = days.holiday.to_numpy()
    n = len(sites)

    # ---- sites ------------------------------------------------------------------------------
    add("sites", n, "count", "forecasting panel", "sites of the forecasting panel")
    add("trusts", sites.trust.nunique(), "count", f"{n} sites", "NHS trusts of the sites")
    for use in P.USE_ORDER:
        add(
            f"sites, {use}",
            int(sites.use.eq(use).sum()),
            "count",
            f"{n} sites",
            "site use class of the site table",
        )
    add(
        "sites with on-site CHP",
        int(sites.chp.sum()),
        "count",
        f"{n} sites",
        "on-site combined heat and power in the site table",
    )
    raw = pd.read_csv(P.STUDY / "site_factors/sites.csv").set_index("site_code")
    pumps = raw.loc[sites.site_code, "heat_pumps_any"]
    add(
        "sites with heat pumps",
        int(pumps.eq("heat pumps").sum()),
        "count",
        f"{n} sites",
        "heat pumps reported in the estates returns",
    )
    add(
        "sites without heat pumps",
        int(pumps.eq("no heat pumps").sum()),
        "count",
        f"{n} sites",
        "no heat pumps reported in the estates returns",
    )
    add(
        "sites with unknown heat pump status",
        int(pumps.isna().sum()),
        "count",
        f"{n} sites",
        "no estates return matched (the helper's site table counts these as no heat pump)",
    )
    add(
        "sites with CHP and heat pumps",
        int((sites.chp & sites.heat_pump.fillna(False).astype(bool)).sum()),
        "count",
        f"{n} sites",
        "both flags",
    )
    for use in P.USE_ORDER:
        add(
            f"sites with on-site CHP, {use}",
            int((sites.chp & sites.use.eq(use)).sum()),
            "count",
            f"{int(sites.use.eq(use).sum())} sites",
            "on-site CHP by site use",
        )
    for region, count in (
        sites.region.str.replace(" COMMISSIONING REGION", "").str.title().value_counts().items()
    ):
        add(
            f"sites, NHS region {region}",
            int(count),
            "count",
            f"{n} sites",
            "NHS England commissioning region",
        )

    # ---- size -------------------------------------------------------------------------------
    kw, doubled = F.site_mean_kw(y, sites)
    definition = (
        "mean import of the site in the training period, kWh per half-hour times 2, "
        "over half-hours with an original reading; the double-counted meter of one "
        "site removed (level halved)"
    )
    for name, value in (
        ("minimum", kw.min()),
        ("25th percentile", kw.quantile(0.25)),
        ("median", kw.median()),
        ("75th percentile", kw.quantile(0.75)),
        ("maximum", kw.max()),
        ("mean", kw.mean()),
    ):
        add(f"site mean import, {name}", value, "kW", f"{n} sites", definition)
    add(
        "sites with a double-counted meter",
        len(doubled),
        "count",
        f"{n} sites",
        "two meter numbers with identical readings on every shared half-hour",
    )
    add(
        "double-counted site, corrected mean import",
        float(kw.loc[doubled].iloc[0]),
        "kW",
        "1 site",
        "after halving; the panel holds twice this level",
    )
    add(
        "double-counted site, rank by corrected mean import",
        int(kw.rank().loc[doubled].iloc[0]),
        "rank of 77",
        "1 site",
        f"its anonymous index (uncorrected order) is {doubled[0]}",
    )
    add(
        "sites with mean import under 10 kW",
        int((kw < 10).sum()),
        "count",
        f"{n} sites",
        definition,
    )
    add(
        "sites with mean import of 100 kW or more",
        int((kw >= 100).sum()),
        "count",
        f"{n} sites",
        definition,
    )
    for use in P.USE_ORDER:
        add_sites(f"site mean import, {use}", kw[sites.use.eq(use).to_numpy()], "kW", definition)

    # ---- records ----------------------------------------------------------------------------
    have = np.isfinite(arr)
    add(
        "record length",
        len(dates),
        "days",
        f"{dates[0].date()} to {dates[-1].date()}",
        "local days in the panel",
    )
    add(
        "training period length",
        int(train.sum()),
        "days",
        "1 June 2023 to 30 March 2025",
        "local days",
    )
    for name, mask in (("training period", train), ("whole record", np.ones(len(dates), bool))):
        by_site = 100 * have[mask].mean(axis=(0, 1))
        definition = f"share of half-hours with an original reading, {name}"
        add(
            f"readings, {name}, all sites",
            100 * have[mask].mean(),
            "% of half-hours",
            f"{n} sites x {int(mask.sum()) * F.SLOTS} half-hours",
            definition,
        )
        add(
            f"readings, {name}, lowest site",
            by_site.min(),
            "% of half-hours",
            f"{n} sites",
            definition,
        )
        add(
            f"readings, {name}, highest site",
            by_site.max(),
            "% of half-hours",
            f"{n} sites",
            definition,
        )
        add_sites(f"readings, {name}, median site", by_site, "% of half-hours", definition)
    share = have.mean(axis=1)
    add(
        "site-days with all 48 readings",
        100 * (share == 1).mean(),
        "% of site-days",
        "whole record",
        "panel d",
    )
    add(
        "site-days without any reading",
        100 * (share == 0).mean(),
        "% of site-days",
        "whole record",
        "panel d",
    )
    first = pd.Series(dates[have.any(axis=1).argmax(axis=0)])
    add(
        "sites with readings from the first day of the record",
        int((first == dates[0]).sum()),
        "count",
        f"{n} sites",
        f"first day with a reading is {dates[0].date()}",
    )
    add(
        "sites whose first reading falls in February or March 2023",
        int((first > "2022-12-31").sum()),
        "count",
        f"{n} sites",
        f"first day with a reading; latest first day {first.max().date()}, before the "
        "training period starts",
    )
    for day in ("2023-03-26", "2024-03-31", "2025-03-30", "2026-03-29"):
        k = dates.get_loc(pd.Timestamp(day))
        add(
            f"sites with a reading at 01:00 or 01:30 on {day}",
            int(have[k, 2:4].any(axis=0).sum()),
            "count",
            f"{n} sites",
            "the local hour that the clocks skip",
        )
        add(
            f"readings on the clock-change day {day}",
            100 * have[k].mean(),
            "% of half-hours",
            f"{n} sites",
            "share of the day's half-hours with an original reading",
        )

    # ---- day types --------------------------------------------------------------------------
    daily = F.daily_import(arr)
    base = F.nanmean(daily[ordinary], axis=0)
    kinds = {
        "Monday": train & (dow == 0) & ~holiday,
        "Friday": train & (dow == 4) & ~holiday,
        "Saturday": train & (dow == 5) & ~holiday,
        "Sunday": train & (dow == 6) & ~holiday,
        "weekday bank holiday": train & holiday & (dow < 5),
    }
    add(
        "ordinary weekdays in the training period",
        int(ordinary.sum()),
        "days",
        "training",
        "Monday to Friday, not a bank holiday",
    )
    definition = (
        "mean daily import on these days in % of the site's mean daily import on "
        "ordinary weekdays; complete days"
    )
    for name, mask in kinds.items():
        ratio = 100 * F.nanmean(daily[mask], axis=0) / base
        add_sites(
            f"daily import, {name}",
            ratio,
            "% of ordinary weekday",
            definition,
            f"{n} sites, {int(mask.sum())} days",
        )
        add(
            f"daily import, {name}, mean over sites",
            ratio.mean(),
            "% of ordinary weekday",
            f"{n} sites, {int(mask.sum())} days",
            definition,
        )
    weekend = 100 * F.nanmean(daily[kinds["Saturday"] | kinds["Sunday"]], axis=0) / base
    add_sites("daily import, weekend", weekend, "% of ordinary weekday", definition)
    add(
        "sites with weekend daily import under 60% of a weekday",
        int((weekend < 60).sum()),
        "count",
        f"{n} sites",
        definition,
    )
    add(
        "sites with weekend daily import of 90% or more of a weekday",
        int((weekend >= 90).sum()),
        "count",
        f"{n} sites",
        definition,
    )

    # ---- time of day ------------------------------------------------------------------------
    weekday_profile = F.nanmean(arr[ordinary], axis=0)  # 48 x sites, kWh
    sunday_profile = F.nanmean(arr[kinds["Sunday"]], axis=0)
    saturday_profile = F.nanmean(arr[kinds["Saturday"]], axis=0)
    for slot in (24, 6):
        t = slot_time(slot)
        add_sites(
            f"Sunday import at {t}",
            100 * sunday_profile[slot] / weekday_profile[slot],
            "% of ordinary weekday at the same half-hour",
            f"mean of the half-hour stamped {t} on Sundays over the mean on ordinary "
            "weekdays, within the site",
        )
        add_sites(
            f"Saturday import at {t}",
            100 * saturday_profile[slot] / weekday_profile[slot],
            "% of ordinary weekday at the same half-hour",
            f"mean of the half-hour stamped {t} on Saturdays over the mean on ordinary "
            "weekdays, within the site",
        )
    scaled_week = 100 * weekday_profile / base  # % of the ordinary weekday daily mean
    scaled_sun = 100 * sunday_profile / base
    for slot in (24, 4, 6):
        t = slot_time(slot)
        gap = np.median(scaled_week[slot]) - np.median(scaled_sun[slot])
        add(
            f"weekday minus Sunday at {t}, medians of the scaled profiles",
            gap,
            "points of the ordinary weekday daily mean",
            f"{n} sites",
            "briefing measure: median over sites of the weekday profile minus median over sites "
            "of the Sunday profile, each site scaled by its ordinary weekday daily mean",
        )
        add(
            f"weekday profile at {t}, median site",
            np.median(scaled_week[slot]),
            "% of the ordinary weekday daily mean",
            f"{n} sites",
            "as above",
        )
        add(
            f"Sunday profile at {t}, median site",
            np.median(scaled_sun[slot]),
            "% of the ordinary weekday daily mean",
            f"{n} sites",
            "as above",
        )
    peak = weekday_profile.argmax(axis=0)
    hours = pd.Series(peak / 2.0)
    definition = (
        "half-hour (stamp) with the highest mean import on ordinary weekdays, within "
        "the site; hours after local midnight"
    )
    add_sites("time of the weekday peak", hours, "hours", definition)
    add("time of the weekday peak, earliest site", hours.min(), "hours", f"{n} sites", definition)
    add("time of the weekday peak, latest site", hours.max(), "hours", f"{n} sites", definition)
    blocks = pd.cut(
        hours,
        [0, 8, 10, 12, 14, 16, 24],
        right=False,
        labels=[
            "before 08:00",
            "08:00 to 09:30",
            "10:00 to 11:30",
            "12:00 to 13:30",
            "14:00 to 15:30",
            "16:00 or later",
        ],
    )
    for name, count in blocks.value_counts(sort=False).items():
        add(f"sites with the weekday peak {name}", int(count), "count", f"{n} sites", definition)
    no_chp = ~sites.chp.to_numpy()
    add_sites(
        "time of the weekday peak, sites without on-site CHP", hours[no_chp], "hours", definition
    )
    trough = pd.Series(weekday_profile.argmin(axis=0) / 2.0)
    blocks = pd.cut(
        trough,
        [0, 7, 17, 24],
        right=False,
        labels=["00:00 to 06:30", "07:00 to 16:30", "17:00 to 23:30"],
    )
    for name, count in blocks.value_counts(sort=False).items():
        add(
            f"sites with the weekday minimum {name}",
            int(count),
            "count",
            f"{n} sites",
            "half-hour (stamp) with the lowest mean import on ordinary weekdays",
        )
    add_sites(
        "weekday peak half-hour over weekday minimum half-hour",
        weekday_profile.max(axis=0) / weekday_profile.min(axis=0),
        "ratio",
        "highest over lowest half-hour of the mean ordinary weekday profile, within the site",
    )

    # ---- night floor and weekend daytime (panel f) ------------------------------------------
    day_mean = F.nanmean(arr[ordinary, F.DAY_SLOTS], axis=(0, 1))
    night = 100 * F.nanmean(arr[train, F.NIGHT_SLOTS], axis=(0, 1)) / day_mean
    rest = 100 * F.nanmean(arr[train & (dow >= 5), F.DAY_SLOTS], axis=(0, 1)) / day_mean
    night_def = (
        "mean import 02:00 to 04:00 on all days in % of the mean import 10:00 to 16:00 "
        "on ordinary weekdays, within the site"
    )
    rest_def = (
        "mean import 10:00 to 16:00 on Saturdays and Sundays in % of the mean import "
        "10:00 to 16:00 on ordinary weekdays, within the site"
    )
    add_sites("night import", night, "% of weekday daytime import", night_def)
    add_sites("weekend daytime import", rest, "% of weekday daytime import", rest_def)
    for use in P.USE_ORDER:
        member = sites.use.eq(use).to_numpy()
        add_sites(f"night import, {use}", night[member], "% of weekday daytime import", night_def)
        add(
            f"night import, {use}, mean over sites",
            night[member].mean(),
            "% of weekday daytime import",
            f"{int(member.sum())} sites",
            night_def,
        )
        add_sites(
            f"weekend daytime import, {use}", rest[member], "% of weekday daytime import", rest_def
        )
    add_sites(
        "night import, sites without on-site CHP",
        night[no_chp],
        "% of weekday daytime import",
        night_def,
    )
    add_sites(
        "night import, sites with on-site CHP",
        night[~no_chp],
        "% of weekday daytime import",
        night_def,
    )
    add(
        "night import, lowest site",
        night.min(),
        "% of weekday daytime import",
        f"{n} sites",
        night_def,
    )
    add(
        "night import, highest site",
        night.max(),
        "% of weekday daytime import",
        f"{n} sites",
        night_def + "; a mental health site with on-site CHP, outside the range of panel f",
    )
    add(
        "sites with night import above weekday daytime import",
        int((night > 100).sum()),
        "count",
        f"{n} sites",
        night_def,
    )
    add(
        "weekend daytime import, lowest site",
        rest.min(),
        "% of weekday daytime import",
        f"{n} sites",
        rest_def,
    )
    add(
        "weekend daytime import, highest site",
        rest.max(),
        "% of weekday daytime import",
        f"{n} sites",
        rest_def,
    )
    add(
        "sites with weekend daytime import under 50% of weekday daytime import",
        int((rest < 50).sum()),
        "count",
        f"{n} sites",
        rest_def,
    )
    add(
        "rank correlation of night import and weekend daytime import",
        pd.Series(night).corr(pd.Series(rest), method="spearman"),
        "Spearman",
        f"{n} sites",
        "across sites, panel f",
    )
    md = dates.month * 100 + dates.day
    plain = ordinary & ~((md >= 1224) | (md <= 101))
    night_alt = (
        100
        * F.nanmean(arr[train, F.NIGHT_SLOTS], axis=(0, 1))
        / F.nanmean(arr[plain, F.DAY_SLOTS], axis=(0, 1))
    )
    add_sites(
        "night import, weekdays of 24 December to 1 January left out",
        night_alt,
        "% of weekday daytime import",
        "as night import, with the weekdays of 24 December to 1 January left out of the "
        "daytime mean (the definition of the rhythm analysis)",
    )

    # ---- seasons ----------------------------------------------------------------------------
    winter = dates.month.isin([12, 1, 2])
    summer = dates.month.isin([6, 7, 8])
    for name, mask in (("ordinary weekdays", ordinary), ("all days", train)):
        ratio = (
            100 * F.nanmean(daily[mask & winter], axis=0) / F.nanmean(daily[mask & summer], axis=0)
        )
        add_sites(
            f"winter daily import, {name}",
            ratio,
            "% of summer daily import",
            "mean daily import in December to February in % of the mean in June to "
            f"August, {name}, within the site; two winters and two summers",
            f"{n} sites, {int((mask & winter).sum())} winter and "
            f"{int((mask & summer).sum())} summer days",
        )
        if name == "ordinary weekdays":
            add_sites(
                "winter daily import, ordinary weekdays, sites without on-site CHP",
                ratio[no_chp],
                "% of summer daily import",
                "as above",
            )
            add_sites(
                "winter daily import, ordinary weekdays, sites with on-site CHP",
                ratio[~no_chp],
                "% of summer daily import",
                "as above",
            )
            add(
                "sites with higher winter than summer daily import",
                int((ratio > 100).sum()),
                "count",
                f"{n} sites",
                "as above, ordinary weekdays",
            )

    # ---- temperature (panel g) --------------------------------------------------------------
    resp, count = F.temperature_response(arr, dates, sites)
    temp = F.daily_temperature(sites, dates)
    add(
        "daily mean temperature, lowest site-day",
        float(temp[train].min().min()),
        "degrees C",
        "training",
        "ERA5 2 m temperature at the sites, local days",
    )
    add(
        "daily mean temperature, highest site-day",
        float(temp[train].max().max()),
        "degrees C",
        "training",
        "ERA5 2 m temperature at the sites, local days",
    )
    definition = (
        "mean daily import on ordinary weekdays in this temperature bin in % of the "
        "site's mean on ordinary weekdays of 14 to 16 degrees C; sites with 3 or more "
        "days in the bin"
    )
    for chp in (False, True):
        part = resp.loc[:, (sites.chp == chp).to_numpy()]
        name = P.st.CHP_NAMES[chp]
        for left in (-2.0, 0.0, 4.0, 8.0, 18.0, 20.0, 22.0):
            v = part.loc[left].dropna()
            add_sites(
                f"import at {left:g} to {left + 2:g} degrees C, {name}",
                v,
                "% of import at 14 to 16 degrees C",
                definition,
                f"{len(v)} of {part.shape[1]} sites",
            )
    cold = resp.loc[-2.0]
    add(
        "sites without CHP importing 20% or more above reference at -2 to 0 degrees C",
        int((cold[no_chp] >= 120).sum()),
        "count",
        f"{int(cold[no_chp].notna().sum())} sites",
        definition,
    )
    add(
        "site-days in the temperature analysis",
        int(count.sum().sum()),
        "site-days",
        "training",
        "complete ordinary weekdays with a temperature",
    )

    # ---- mean week by use (panel c) and the year by time of day (panel e) -------------------
    week = site_weeks(arr, days)
    for use in P.USE_ORDER:
        profile = np.median(week[:, sites.use.eq(use).to_numpy()], axis=1)
        for name, k in (("highest", profile.argmax()), ("lowest", profile.argmin())):
            day = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            add(
                f"mean week, {use}, {name} half-hour",
                profile[k],
                "% of site mean",
                f"{int(sites.use.eq(use).sum())} sites, {day[k // F.SLOTS]} "
                f"{slot_time(k % F.SLOTS)}",
                "panel c: median over the sites of a use of each site's mean ordinary week",
            )
    start, end, share = best_year(arr, dates)
    in_year = (dates >= start) & (dates <= end)
    add(
        "readings in the 12 months of panel e",
        100 * share,
        "% of half-hours",
        f"{start.date()} to {end.date()}",
        "the window of 12 calendar months with the largest share of original readings",
    )
    scaled = 100.0 * arr[in_year] / F.nanmean(arr[in_year], axis=(0, 1))
    year_days = dates[in_year]
    plain = days.ordinary.to_numpy()[in_year]
    seasons = {"December to February": [12, 1, 2], "June to August": [6, 7, 8]}
    for slot in (24, 36, 6):
        for name, months in seasons.items():
            keep = plain & year_days.month.isin(months)
            add_sites(
                f"import at {slot_time(slot)} on ordinary weekdays, {name}",
                F.nanmean(scaled[keep, slot], axis=0),
                "% of site annual mean",
                "mean of the half-hour on the ordinary weekdays of the season in the 12 months "
                "of panel e, within the site",
                f"{n} sites, {int(keep.sum())} days",
            )

    # ---- week-to-week variability (panel h, not drawn) --------------------------------------
    weekly = y.loc[F.TRAIN_START : F.TRAIN_LAST_STAMP]
    grouped = weekly.resample("W-SUN")
    full = grouped.size() == 7 * F.SLOTS
    means = grouped.mean().where(grouped.count() >= 0.85 * 7 * F.SLOTS)
    means[~full.to_numpy()] = np.nan
    change = 100 * means.diff().abs().median() / means.median()
    definition = (
        "median absolute change of the weekly mean import between adjacent weeks in % "
        "of the site's median weekly mean; Monday-to-Sunday weeks of the training "
        "period with 85% or more of their readings"
    )
    add_sites(
        "week-to-week change of the weekly mean import",
        change,
        "% of the usual week",
        definition,
        f"{n} sites, {int(full.sum())} full weeks",
    )
    add(
        "week-to-week change, lowest site",
        change.min(),
        "% of the usual week",
        f"{n} sites",
        definition,
    )
    add(
        "week-to-week change, highest site",
        change.max(),
        "% of the usual week",
        f"{n} sites",
        definition,
    )
    add(
        "week-to-week change, upper bound of the most stable third",
        change.quantile(1 / 3),
        "% of the usual week",
        f"{n} sites",
        definition,
    )
    add(
        "week-to-week change, lower bound of the least stable third",
        change.quantile(2 / 3),
        "% of the usual week",
        f"{n} sites",
        definition,
    )

    out = pd.DataFrame(ROWS)
    out.to_csv(P.FIG / "fig1_statistics.csv", index=False, float_format="%.4g")
    with pd.option_context(
        "display.width", 250, "display.max_colwidth", 70, "display.max_rows", 400
    ):
        print(out.drop(columns="definition").round(2).to_string(index=False))
    print("data ", P.FIG / "fig1_statistics.csv")


if __name__ == "__main__":
    main()
