"""Audit forecast availability and check whether any single site or trust changes the result."""

import json
from datetime import timedelta

import numpy as np
import pandas as pd
from common_direct import HERE, V2, panel
from tree_direct import extract


def availability(c, test, sub):
    with np.load(V2 / "panel.npz") as z:
        y = z["y"].astype(float)
        hist = z["hist"].astype(float)
        flags = z["holiday"][::48]
    with np.load(V2 / "inputs/temperature_cases_d01.npz") as z:
        f = z["future"].astype(float)
        past = z["past"]
        daily = past.reshape(-1, 48, 77).mean(1, dtype=float)
        recent = z["pre7_mean"].astype(float)
        assert np.all(z["complete"][sub.source])
        for k in ("day", "first", "last", "j"):
            assert np.array_equal(c[k], z[k])
    with np.load(V2 / "inputs/temperature_test_d01.npz") as t:
        np.testing.assert_array_equal(f[sub.source], t["future"][sub.index, -48:])
        assert np.array_equal(test.day, t["day"]) and np.array_equal(test.j, t["j"])
    s = sub.j.to_numpy()
    np.testing.assert_allclose(
        recent[sub.source],
        past[sub["last"].to_numpy()[:, None] - np.arange(336), s[:, None]].mean(
            axis=1, dtype=float
        ),
        atol=1e-5,
        rtol=1e-5,
    )
    past_days = sub.d.to_numpy() - 1 - np.argmax(np.isfinite(y), axis=0)[s] // 48
    assert min(past_days) >= 728
    use = c.eligible & ~c.clock_change & c.observed.eq(48) & c.usable
    train = c[use & c.split.eq("train")]
    val = c[use & c.split.eq("validation")]
    assert train.day.max() + timedelta(days=1) <= val.issue.min()
    assert val.day.max() + timedelta(days=1) <= test.issue.min()
    # In each split change all imports and all filled meter readings after the cutoff.
    # Alter the series of historical temperature forecasts from the date of issue.
    # The target changes, while every predictor and its scaling factor must agree.
    checked = 0
    for part in (train, val, sub):
        cases = c.loc[part.source] if "source" in part else part
        dates = np.sort(cases.d.unique())
        for d in dates[[0, len(dates) // 2, -1]]:
            g = cases.loc[cases.d == d]
            idx = g.index
            last = g["last"].iloc[0]
            x, a, m = extract(g, y, hist, flags, f[idx], recent[idx], daily)
            changed_y = y.copy()
            changed_hist = hist.copy()
            changed_temp = daily.copy()
            changed_y[last + 1 :] += 2000
            changed_hist[last + 1 :] += 2000
            changed_temp[d - 1 :] += 100
            xx, b, n = extract(g, changed_y, changed_hist, flags, f[idx], recent[idx], changed_temp)
            pd.testing.assert_frame_equal(x, xx, check_exact=True)
            np.testing.assert_array_equal(m, n)
            np.testing.assert_allclose((b - a) * m, 2000)
            checked += len(g)
    audit = dict(
        eligible_test=len(test),
        peak_test=len(sub),
        weather_aligned=len(sub),
        minimum_history_days=int(min(past_days)),
        features=len(x.columns),
        altered_future_cases=checked,
        dates_checked=9,
    )
    for name, g in [("train", train), ("validation", val), ("score", sub)]:
        audit[name] = dict(
            n=len(g),
            sites=g.j.nunique(),
            dates=g.day.nunique(),
            first=str(g.day.min().date()),
            last=str(g.day.max().date()),
        )
    print(audit)
    (HERE / "availability.json").write_text(json.dumps(audit, indent=2))


def influence():
    sites = pd.read_csv(HERE / "sites.csv")
    roster = pd.read_csv(V2 / "roster.csv").sort_values("j")
    assert np.array_equal(roster.j, range(77))
    scores = sites.pivot(index="j", columns="model", values="crps")
    assert np.array_equal(scores.index, roster.j)
    rows = []
    for group in ("j", "trust"):
        labels = roster[group].to_numpy()
        for ref in ("historical", "historical_meter", "historical_refit", "historical_static"):
            for method in scores:
                if method == ref:
                    continue
                delta = (scores[method] - scores[ref]).to_numpy()
                changes = [delta[labels != i].mean() for i in np.unique(labels)]
                rows.append(
                    dict(
                        method=method,
                        reference=ref,
                        omitted=group,
                        difference=delta.mean(),
                        min_change=min(changes),
                        max_change=max(changes),
                        groups=len(changes),
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "influence.csv", index=False, float_format="%.8f")
    print(frame.query("reference=='historical'").round(3).to_string(index=False))


if __name__ == "__main__":
    availability(*panel())
    influence()
