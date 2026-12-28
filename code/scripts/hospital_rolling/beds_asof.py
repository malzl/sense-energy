"""Reconstruct local KH03 features from the newest reporting quarter available at issue."""

import os

import numpy as np
import pandas as pd
from grid import DATA, OUT, PRIV, load, save

# isort: split
from beds import link_roster


def build():
    a = load("main")
    days = pd.to_datetime(a["wall"][::48])
    roster = link_roster()
    np.testing.assert_array_equal(roster.j, np.arange(len(a["scale"])))
    dated = pd.read_csv(OUT / "beds_vintages.csv", parse_dates=["eligible_from", "quarter_end"])
    # A revision can be released after a more recent quarter. Eligibility starts
    # at local midnight the day after the workbook or revision becomes available.
    calendar = dated.sort_values(["eligible_from", "quarter_end"]).drop_duplicates(
        "eligible_from", keep="last"
    )
    calendar = calendar[calendar.quarter_end.eq(calendar.quarter_end.cummax())]
    chosen = calendar.set_index("eligible_from").quarter_end.reindex(days, method="ffill")
    q = dated.quarter_end.to_numpy()
    available = dated.eligible_from.to_numpy()[:, None] <= days.to_numpy()[None, :]
    expected = np.where(available, q[:, None], np.datetime64("1900-01-01")).max(axis=0)
    expected[~available.any(0)] = np.datetime64("NaT", "ns")
    np.testing.assert_array_equal(chosen.to_numpy(), expected)
    # Check every issue, including the early-morning origins and UK clock changes.
    issue = a["anchors"][:, None] + np.arange(0, 48, 12)
    t = pd.DatetimeIndex(a["wall"][issue.ravel()]).tz_localize("Europe/London")
    np.testing.assert_array_equal(t.asi8, a["utc"][issue.ravel()])
    eligible = dated.eligible_from.dt.tz_localize("Europe/London").array.asi8
    by_issue = np.where(eligible[:, None] <= t.asi8, q[:, None], np.datetime64("1900-01-01"))
    np.testing.assert_array_equal(by_issue.max(axis=0), chosen.to_numpy()[issue.ravel() // 48])
    x = pd.read_parquet(DATA / "interim/kh03_quarterly_2024_26.parquet")
    x = x[x.sector.eq("Total")].copy()
    x["quarter_end"] = pd.to_datetime(x.quarter_end)
    x["occupied_fraction"] = x.occupied / x.available.replace(0, np.nan)
    old = load("local")
    fields = {}
    for k in ("available", "occupied_fraction"):
        z = x.pivot(index="quarter_end", columns="ods_code", values=k)
        values = z.reindex(index=chosen, columns=roster.ods_code).to_numpy("f")
        changes = ~np.isclose(values, old[k], equal_nan=True, atol=0, rtol=0)
        np.testing.assert_array_equal(
            days[changes.any(axis=1)], pd.date_range("2025-11-26", "2026-02-19")
        )
        print(
            k, values.shape, "changed", changes.sum(), "site-days at", changes.any(0).sum(), "sites"
        )
        fields[k] = values
    path = PRIV / "beds_asof.npz"
    if not path.exists():
        save(path, **fields)
    with np.load(path) as f:
        assert set(f.files) == set(fields)
        for k, values in fields.items():
            np.testing.assert_array_equal(f[k], values)
    print("Verified", path.name, "for", issue.size, "scheduled issues")


if __name__ == "__main__":
    os.umask(0o077)
    build()
