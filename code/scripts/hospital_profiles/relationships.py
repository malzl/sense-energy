"""Part I figure data. Compare observed imports on the same calendar support.

Rank dates by context alone, within site, year, calendar month and weekday.
Keep the two ends of each group, averaging tied dates. Retain the middle
dates in the denominators. No fitted electricity forecasts enter this script.
"""

import numpy as np
import pandas as pd
from cohort import OUT, cohort
from linked import day_ahead, mean, paired_days, source, write_activity


def weekend_pairs(dates, holiday, paired):
    """Local plotting arrays only. Never export site records in figure data."""
    ref = mean(paired[(dates.weekday < 5) & ~holiday])
    return 100 * (1 - mean(paired[(dates.weekday >= 5) & ~holiday]) / ref)


def spread(values):
    lo, mid, hi = np.nanpercentile(values, [25, 50, 75])
    return dict(q25=lo, median=mid, q75=hi)


def activity(roster):
    dates, h, clock, paired, _ = paired_days()
    wd = (dates.weekday < 5) & ~h
    valid = np.isfinite(paired[:, :, 0])
    assert np.array_equal(valid, np.isfinite(paired[:, :, 1])) and not valid[clock].any()
    counts, _, _, unique = source()
    codes = unique.loc[roster.site[roster.site.isin(unique.index)]].to_numpy()
    other = counts.drop(columns=codes).to_numpy(dtype=float)
    assert counts.index.equals(dates) and other.shape == (366, 602)
    # Some of the 602 areas have missing observations. A fixed comparator
    # avoids interpreting changes in the reporting set as more visits.
    fixed = other[:, np.isfinite(other).all(0)]
    assert fixed.shape == (366, 500) and np.nanmin(other) > 0
    ref = mean(paired[wd])
    stable = np.min([valid[wd & (dates.month == m)].sum(0) for m in range(1, 13)], axis=0) >= 10
    rows = []
    for label, selection in [("All", np.ones(len(ref), bool)), ("Stable", stable)]:
        for m in range(13):
            use = wd & (dates.month == m) if m else (dates.weekday >= 5) & ~h
            values = (100 * mean(paired[use]) / ref if m else weekend_pairs(dates, h, paired))[
                selection
            ]
            values = values[np.isfinite(values).all(axis=1)]
            meta = dict(
                sample=label,
                period=str(m) if m else "Weekend reduction",
                sites=len(values),
                site_days=valid[use][:, selection].sum(),
            )
            for name, val in [
                ("visits", values[:, 0]),
                ("imports", values[:, 1]),
                ("paired_gap", values[:, 0] - values[:, 1]),
            ]:
                rows.append(dict(**meta, metric=name, **spread(val), positive=(val > 0).sum()))
    write_activity(rows, "activity_contrasts.csv")
    # Check for a change common to unlinked locations. All ratios use
    # ordinary weekdays. The linked shares use the same dates as imports.
    nov, dec = wd & (dates.month == 11), wd & (dates.month == 12)
    changes = []
    for name, values in [
        ("visits", paired[:, :, 0]),
        ("imports", paired[:, :, 1]),
        ("other_areas", other),
        ("visits_over_other_total", paired[:, :, 0] / np.nansum(other, axis=1, keepdims=True)),
        ("fixed_areas", fixed),
        ("visits_over_fixed_total", paired[:, :, 0] / fixed.sum(1, keepdims=True)),
    ]:
        pct = 100 * (mean(values[dec]) / mean(values[nov]) - 1)
        assert np.isfinite(pct).all()
        changes.append(
            dict(
                metric=name,
                areas=len(pct),
                nov_days=np.isfinite(values[nov]).sum(),
                dec_days=np.isfinite(values[dec]).sum(),
                **spread(pct),
            )
        )
    write_activity(changes, "activity_december.csv")
    i, j = np.where(valid & ~h[:, None])
    frame = pd.DataFrame(dict(day=dates[i], j=j, visits=paired[i, j, 0], daily=paired[i, j, 1]))
    rows = compare(frame, "visits", ["visits", "daily"], "All")
    frame["visits"] /= fixed.sum(1)[i]
    rows.extend(compare(frame, "visits", ["visits", "daily"], "Share of fixed total"))
    write_activity(rows, "activity_extremes.csv")


def compare(frame, key, relative, group):
    """Equal cells per site. Scale energy and counts by all matched days at the site."""
    keys = ["j", frame.day.dt.strftime("%Y-%m-%w").rename("cell")]
    cells = frame.groupby(keys)[key]
    low, high = cells.transform("min"), cells.transform("max")
    keep = (cells.transform("size") >= 2) & (low < high)
    enough = keep.groupby(frame.j).transform("sum") >= 30
    f = frame.loc[keep & enough].copy()
    f["cell"] = keys[1].loc[f.index]
    f[relative] = 100 * f[relative] / f.groupby("j")[relative].transform("mean")
    fields = f.columns.difference(["day", "cell", "j"])
    parts = []
    for edge in [low, high]:
        sel = f.loc[frame.loc[f.index, key].eq(edge.loc[f.index])]
        parts.append(sel.groupby(["j", "cell"])[fields].mean())
    assert parts[0].index.equals(parts[1].index)
    a, b = [x.groupby(level="j").mean() for x in parts]
    assert (b[key] > a[key]).all() and len(parts[0]) == f.groupby(["j", "cell"]).ngroups
    out = []
    for field in fields:
        for level, val in [
            ("low", a[field]),
            ("high", b[field]),
            ("paired_change", b[field] - a[field]),
        ]:
            out.append(
                dict(
                    group=group,
                    sites=len(val),
                    site_days=len(f),
                    cells=len(parts[0]),
                    metric=field,
                    level=level,
                    **spread(val),
                    positive=(val > 0).sum(),
                )
            )
    return out


def summer(d, r, y, h, clock, temperature):
    use = d.year.isin([2023, 2024]) & d.month.isin([6, 7, 8]) & ~h & ~clock & (d.weekday < 5)
    i, j = np.where(np.isfinite(y).all(1) & use[:, None])
    z = y[i, :, j]
    peaks = z == z.max(axis=1, keepdims=True)
    frame = pd.DataFrame(
        dict(
            day=d[i],
            j=j,
            temperature_c=temperature[i, j],
            daily=z.sum(1),
            night=z[:, :12].sum(1),
            afternoon=z[:, 28:36].sum(1),
            peak_14_18=100 * peaks[:, 28:36].sum(1) / peaks.sum(1),
        )
    )
    assert frame.notna().all().all()
    groups = np.where(r.acute, "Acute", np.where(r.inpatient, "Other inpatient", "Other clinical"))
    rows = []
    for label in np.unique(groups):
        subset = frame[groups[j] == label]
        for period in ("Pooled", "2023", "2024"):
            sample = subset if period == "Pooled" else subset[subset.day.dt.year == int(period)]
            contrasts = compare(sample, "temperature_c", ["daily", "afternoon", "night"], label)
            rows.extend(dict(period=period, **row) for row in contrasts)
    pd.DataFrame(rows).to_csv(OUT / "temperature_contrasts.csv", index=False, float_format="%.8g")


def run():
    d, r, y, h, clock = cohort()
    activity(r)
    summer(d, r, y, h, clock, day_ahead(d, r)["temperature_c"])


if __name__ == "__main__":
    run()
