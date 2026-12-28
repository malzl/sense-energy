"""Supply the Part I figure agent with aggregate profiles for existing calendar matches.

Keep the selection, denominators, treatment of ties and weighting in relationships.compare.
No raw or site-specific records are written. No electricity forecasts are fitted or scored.
"""

import numpy as np
import pandas as pd
from cohort import OUT, PANEL, cohort
from linked import ATTRIBUTION, paired_days, source
from relationships import compare

DEST = OUT / "figure_agent" / "matched_profiles.csv"


def profiles(frame, kwh, key, group, reference):
    """Describe the two sets of dates and their paired differences by local half hour."""
    assert kwh.shape == (len(frame), 48) and np.isfinite(kwh).all()
    assert frame[key].notna().all()
    # Normalise each interval only after selecting the common eligible days.
    slot = [f"slot{i}" for i in range(48)]
    kw = [f"kw{i}" for i in range(48)]
    frame = pd.concat(
        [
            frame.reset_index(drop=True),
            pd.DataFrame(kwh, columns=slot),
            pd.DataFrame(2 * kwh, columns=kw),
        ],
        axis=1,
    )
    frame["daily"] = kwh.sum(1)
    relative = ["daily", *slot]
    if key == "temperature_c":
        frame["night"] = kwh[:, :12].sum(1)
        frame["afternoon"] = kwh[:, 28:36].sum(1)
        relative.extend(["night", "afternoon"])
    else:
        relative.append("visits")

    result = pd.DataFrame(compare(frame, key, relative, group)).set_index(["metric", "level"])
    # Full-day and window contrasts are checks against the approved results. They
    # cannot be recovered by averaging the plotted half-hourly medians.
    check = reference.set_index(["metric", "level"]).drop(
        index="peak_14_18", level="metric", errors="ignore"
    )
    assert set(check.index) == {
        (m, v) for m in set(relative + [key]) - set(slot) for v in ("low", "high", "paired_change")
    }
    fields = ["sites", "site_days", "cells", "positive", "q25", "median", "q75"]
    np.testing.assert_allclose(result.loc[check.index, fields], check[fields], rtol=2e-6, atol=2e-5)
    delta = result.xs("paired_change", level="level").loc[slot]
    out = pd.DataFrame(
        {
            "selection": key,
            "group": group,
            "slot": np.arange(48),
            "local_start": [f"{i // 2:02d}:{30 * (i % 2):02d}" for i in range(48)],
            "sites": delta.sites.to_numpy(),
            "site_days": delta.site_days.to_numpy(),
            "comparisons": delta.cells.to_numpy(),
            "low_kw": result.xs("low", level="level").loc[kw, "median"].to_numpy(),
            "high_kw": result.xs("high", level="level").loc[kw, "median"].to_numpy(),
            "delta_pct_q25": delta.q25.to_numpy(),
            "delta_pct_median": delta["median"].to_numpy(),
            "delta_pct_q75": delta.q75.to_numpy(),
            "sites_higher": delta.positive.to_numpy(),
            "attribution": ATTRIBUTION
            if key == "visits"
            else "TIGGE forecasts © European Centre for Medium-Range Weather Forecasts (ECMWF), CC BY-NC 4.0.",
        }
    )
    assert (out.delta_pct_q25 <= out.delta_pct_median).all() and (
        out.delta_pct_median <= out.delta_pct_q75
    ).all()
    return out


def run():
    d, r, y, h, cc = cohort()
    # The archived control was checked against the TIGGE extraction in linked.day_ahead.
    with np.load(PANEL / "inputs/temperature_test_d01.npz") as f:
        t = f["past"].reshape(y.shape).mean(1, dtype=float)
    summer = d.year.isin([2023, 2024]) & d.month.isin([6, 7, 8]) & (d.weekday < 5) & ~h & ~cc
    groups = np.where(r.acute, "Acute", np.where(r.inpatient, "Other inpatient", "Other clinical"))
    ref = pd.read_csv(OUT / "temperature_contrasts.csv").query("period=='Pooled'")
    tables = []
    for group in ("Acute", "Other inpatient", "Other clinical"):
        i, j = np.where(summer[:, None] & (groups == group)[None, :] & np.isfinite(y).all(1))
        frame = pd.DataFrame(dict(day=d[i], j=j, temperature_c=t[i, j]))
        tables.append(profiles(frame, y[i, :, j], "temperature_c", group, ref[ref.group == group]))
    dates, holiday, clock, paired, _ = paired_days()
    i, j = np.where((~holiday & ~clock)[:, None] & np.isfinite(paired).all(2))
    link = r.j[r.site.isin(source()[-1].index)].to_numpy()
    z = y[d.get_indexer(dates)[i], :, link[j]]
    np.testing.assert_allclose(z.sum(1), paired[i, j, 1])
    visits = pd.DataFrame(dict(day=dates[i], j=j, visits=paired[i, j, 0]))
    ref = pd.read_csv(OUT / "activity_extremes.csv").query("group=='All'")
    tables.append(profiles(visits, z, "visits", "All", ref))
    out = pd.concat(tables, ignore_index=True)
    assert len(out) == 192 and not out.duplicated(["selection", "group", "slot"]).any()
    assert np.isfinite(out.select_dtypes(include="number")).all().all()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DEST, index=False, float_format="%.8g")
    print(out.groupby(["selection", "group"])[["sites", "site_days", "comparisons"]].first())
    print("All existing paired contrasts agree. Wrote", DEST)


if __name__ == "__main__":
    run()
