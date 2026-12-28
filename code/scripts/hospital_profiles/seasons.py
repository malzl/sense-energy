"""Descriptive associations of import profiles with day-ahead forecast temperature."""

import numpy as np
import pandas as pd
from cohort import OUT
from linked import daily_context


def calculate(dates, roster, imports, holiday, clock, met):
    # Compare complete ordinary weekdays in the two summers and winters before testing.
    records = []
    curves = []
    ordinary = (dates.dayofweek < 5) & ~holiday & ~clock
    years = dates.year - (dates.month < 6).astype(int)
    cell = dates.strftime("%Y-%m-%w")
    use = np.where(
        roster.acute, "Acute", np.where(roster.inpatient, "Other inpatient", "Other clinical")
    )
    for name, months in [("Summer", [6, 7, 8]), ("Winter", [12, 1, 2])]:
        for label, which in [("2023/24", [2023]), ("2024/25", [2024]), ("Pooled", [2023, 2024])]:
            selected = ordinary & dates.month.isin(months) & years.isin(which)
            for j in roster.j:
                idx = selected & np.isfinite(imports[:, :, j]).all(1)
                if not idx.any():
                    continue
                x = np.column_stack(
                    [
                        met[k][idx, j]
                        for k in [
                            "temperature_c",
                            "net_solar_kwh_m2",
                            "humidity_pct",
                            "wind_ms",
                            "precipitation_mm",
                        ]
                    ]
                )
                x[:, -1] = np.log1p(x[:, -1])
                y = imports[idx, :, j]
                # Drop singleton cells before computing the site-specific reference.
                g = pd.DataFrame(np.column_stack([x, y])).groupby(cell[idx])
                keep = g[0].transform("size") >= 2
                if keep.sum() < 30:
                    continue
                v = g.obj.loc[keep].to_numpy()
                z = v - g.transform("mean").loc[keep].to_numpy()
                ref = v[:, 5:].mean(0)
                assert np.isfinite(z).all() and (ref > 0).all()
                for adjustment, nx in [("Calendar", 1), ("With solar", 2), ("With weather", 5)]:
                    b, _, rank, _ = np.linalg.lstsq(z[:, :nx], z[:, 5:], rcond=None)
                    assert rank == nx
                    rate = 100 * b[0] / ref
                    daily = 100 * b[0].sum() / ref.sum()
                    np.testing.assert_allclose(daily, np.average(rate, weights=ref))
                    records.append(
                        dict(
                            season=name,
                            period=label,
                            group=use[j],
                            adjustment=adjustment,
                            site=j,
                            trust=roster.trust.iloc[j].strip(),
                            days=len(v),
                            slope=daily,
                        )
                    )
                    if label == "Pooled":
                        curves.append((name, use[j], adjustment, rate))
    daily = pd.DataFrame(records)
    by = ["season", "period", "group", "adjustment"]
    summary = []
    for keys, frame in daily.groupby(by):
        loo = (
            [np.median(frame.slope[frame.trust != t]) for t in frame.trust.unique()]
            if frame.trust.ne(frame.trust.iloc[0]).any()
            else [np.nan]
        )
        q1, q2, q3 = frame.slope.quantile([0.25, 0.5, 0.75])
        summary.append(
            dict(
                zip(by, keys, strict=True),
                sites=len(frame),
                trusts=frame.trust.nunique(),
                site_days=frame.days.sum(),
                min_days=frame.days.min(),
                positive=frame.slope.gt(0).sum(),
                lower=q1,
                median=q2,
                upper=q3,
                omit_trust_min=min(loo),
                omit_trust_max=max(loo),
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "seasonal_slopes.csv", index=False, float_format="%.8g")
    temp = daily.pivot(
        index=["group", "season", "adjustment", "site"], columns="period", values="slope"
    )
    both = temp.dropna(subset=["2023/24", "2024/25"])
    signs = []
    for keys, b in both.groupby(level=["group", "season", "adjustment"]):
        signs.append(
            dict(
                zip(["group", "season", "adjustment"], keys, strict=True),
                sites=len(b),
                positive_both=((b["2023/24"] > 0) & (b["2024/25"] > 0)).sum(),
                negative_both=((b["2023/24"] < 0) & (b["2024/25"] < 0)).sum(),
            )
        )
    pd.DataFrame(signs).to_csv(OUT / "seasonal_repeat.csv", index=False)
    profiles = []
    for season, group, adjustment in sorted({k[:3] for k in curves}):
        rows = [v for s, g, a, v in curves if (season, group, adjustment) == (s, g, a)]
        vals = np.percentile(rows, [25, 50, 75], axis=0).T
        for slot, (lo, med, hi) in enumerate(vals):
            profiles.append(
                dict(
                    season=season,
                    group=group,
                    adjustment=adjustment,
                    slot=slot,
                    sites=len(rows),
                    lower=lo,
                    median=med,
                    upper=hi,
                )
            )
    pd.DataFrame(profiles).to_csv(OUT / "seasonal_profiles.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    calculate(*daily_context())
