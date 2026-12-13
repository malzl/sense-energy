"""Weekdays in the two years before June 2025, with all 48 original readings."""

import numpy as np
import pandas as pd
from common_paper import load_sites

groups = [
    ("acute", "vermillion", "o"),
    ("other inpatient", "orange", "s"),
    ("other clinical", "black", "^"),
]


def profile():
    y, d, s = load_sites()
    weekday = d.pretest & d.kind.eq("weekday") & ~d.clock_change
    date = pd.DatetimeIndex(d.date[weekday])
    values = y[weekday.to_numpy()].sum(1)
    daily = pd.DataFrame(values, index=date)
    valid = daily.notna()
    scale = daily.mean()
    tabs = []
    for group, _color, _marker in groups:
        idx = s.j[s.type.eq(group)].to_numpy()
        jan = daily.loc[date.month == 1, idx].mean()
        jul = daily.loc[date.month == 7, idx].mean()
        win = daily.loc[np.isin(date.month, [12, 1, 2]), idx].mean()
        summer = daily.loc[np.isin(date.month, [6, 7, 8]), idx].mean()
        b = (100 * (win / summer - 1)).dropna()
        ratios = (100 * daily[idx] / scale[idx]).groupby(date.month).mean()
        print(
            group,
            "jan/jul",
            100 * ((jan / jul).median() - 1),
            "winter-summer",
            b.describe().round(1).to_dict(),
            "winter higher",
            sum(b > 0),
        )
        print("month", ratios.median(axis=1).round(1).to_list(), ratios.count(axis=1).min())
        z = y[weekday.to_numpy()][:, :, idx]
        z[~np.isfinite(z).all(1)[:, None, :].repeat(48, axis=1)] = np.nan
        for mo in range(1, 13):
            v = ratios.loc[mo]
            tabs.append(
                dict(
                    group=group,
                    month=mo,
                    sites=v.count(),
                    median_pct=v.median(),
                    p25=v.quantile(0.25),
                    p75=v.quantile(0.75),
                )
            )
        for lab, sel in [("winter", [12, 1, 2]), ("summer", [6, 7, 8])]:
            slots = (
                100 * np.nanmean(z[np.isin(date.month, sel)], axis=0) / (scale[idx].to_numpy() / 48)
            )
            curve = np.nanmedian(slots, axis=1)
            print(
                lab,
                "peak",
                curve.argmax() / 2,
                curve.max(),
                "am",
                np.nanmedian(slots[14:18].mean(0)),
            )
    print("complete cases", valid.sum().sum(), len(date))
    return pd.DataFrame(tabs)


def legend(fig):
    fig.legend(loc="lower center", frameon=False, ncol=3, handlelength=1.6, columnspacing=1.05)
    fig.subplots_adjust(left=0.16, right=0.975, top=0.975, bottom=0.26)
