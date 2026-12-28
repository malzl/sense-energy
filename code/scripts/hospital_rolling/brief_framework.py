"""Reproduce the Figure 1 inputs on the April 2025 split. No artwork or network I/O.

Run on the host with the native forecast cache and the project Python environment.
Only dates and site-averaged weather inputs are released to the figure work area.
The anonymous hospital case, including all observations, remains local and private.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from cadence_scores import schema
from frozen import inputs, setup, values
from grid import DEST, HALF, PRIV, H, load
from stream import RAM
from verify import exact

FIGURES = DEST.parent / "figure_agent"
PUBLIC = FIGURES / "current/data"
PRIVATE = PRIV / "figure_brief"
OLD_WEEK = FIGURES / "framework/figure1_v2/data/example_week.csv"
ISSUE = pd.Timestamp("2025-10-06 16:30")
GLYPHS = pd.to_datetime(["2025-10-07 10:30", "2025-10-13 12:00"])
TIME = "%Y-%m-%d %H:%M"


def periods(a, cohort):
    wall = pd.to_datetime(a["wall"])
    tr, te, va, ve, ts, stop = map(int, a["split"])
    assert te + 48 == va and ve + 48 == ts
    bounds = (0, tr, te, va, ve, ts, stop)
    labels = ["history", "estimation", "buffer", "validation", "buffer", "test"]
    # History denotes meter coverage only. Visitation has its own coverage row.
    return pd.DataFrame(
        [
            dict(
                cohort=cohort,
                period=label,
                start=wall[i].date().isoformat(),
                end=wall[j - 1].date().isoformat(),
                calendar_days=(j - i) // 48,
            )
            for label, i, j in zip(labels, bounds[:-1], bounds[1:], strict=True)
        ]
    )


def timeline(a, visits):
    main = periods(a, "main")
    assert main.start.iloc[-1] == "2025-04-01" and main.calendar_days.iloc[-1] == 403
    split = pd.concat([main, periods(visits, "visits")], ignore_index=True)
    days = pd.to_datetime(a["wall"][::48])
    start, end = days[0].date().isoformat(), days[-1].date().isoformat()
    dates = days[(a["holiday"][::48] > 0) & (days.dayofweek < 5)]
    hol = pd.DataFrame({"date": dates.strftime("%Y-%m-%d")})
    for r in main.itertuples():
        hol.loc[hol.date.between(r.start, r.end), "period"] = r.period
    hol["in_test"] = hol.period.eq("test")
    assert hol.period.notna().all() and len(hol) == 31 and hol.in_test.sum() == 11
    forecasts = pd.read_csv(DEST / "weather_dates.csv")
    assert len(forecasts) == 1249
    np.testing.assert_array_equal(forecasts.init_utc, days.strftime("%Y-%m-%d"))
    assert forecasts.minimum_members.min() >= 48
    estates = pd.read_csv(DEST.parent / "estate_coverage.csv").query("group == 'all'")
    assert estates.year.tolist() == ["2023/24", "2024/25", "2025/26"]
    linked = days[np.isfinite(visits["visits"]).any(1)]
    assert linked.equals(pd.date_range("2024-01-01", "2024-12-31"))
    rows = [("Grid demand", start, end, "Meter coverage", "")]
    for r in estates.itertuples():
        year = int(r.year[:4])
        rows.append(("ERIC", f"{year}-04-01", f"{year + 1}-03-31", r.year, r.release))
    rows += [
        ("Calendar variables", start, end, "Local dates", ""),
        ("Weather forecasts", start, end, "00 UTC forecast initialisations", ""),
        ("Visitation", "2024-01-01", "2024-12-31", "Daily estimates", ""),
    ]
    bars = pd.DataFrame(rows, columns=["source", "start", "end", "coverage", "release"])
    return split, bars, hol


def weather_controls(a):
    """Two model inputs, both for the 48 slots of the next local calendar date."""
    issue = a["anchors"].astype(int)
    assert len(issue) == 399 and np.all(issue % 48 == 33)
    target = issue[:, None] + np.arange(15, 63)
    times = pd.to_datetime(a["wall"])
    assert np.all(a["clock"][target] == a["clock"][issue - 1, None])
    assert np.all(a["utc"][target] - a["utc"][issue, None] == HALF * np.arange(15, 63))
    start, stop = a["split"][-2:]
    frame = pd.DataFrame({"day": times[start:stop:48]})
    frame["issue_local"] = pd.to_datetime(a["wall"][start:stop:48] - 15 * HALF)
    frame["eligible"] = frame.issue_local.isin(times[issue])
    assert frame.loc[~frame.eligible, "day"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-10-26",
        "2025-10-27",
        "2026-03-29",
        "2026-03-30",
    ]
    np.testing.assert_array_equal(frame.loc[frame.eligible, "day"], times[target[:, 0]])
    for arm, field, column in (
        ("temperature", "temp", "temperature_c"),
        ("normal", "normal", "temperature_clim_c"),
    ):
        model = setup(arm)
        runs = model["runs"][issue]
        stamps = pd.to_datetime(model["wall"][0] + runs * 48 * HALF, utc=True)
        np.testing.assert_array_equal(
            stamps.strftime("%Y-%m-%d"), times[issue].strftime("%Y-%m-%d")
        )
        frame.loc[frame.eligible, "run_utc"] = stamps.strftime("%Y-%m-%dT%H:%MZ")
        temp = values(model, field, target.ravel(), np.repeat(runs, 48)).reshape(399, 48, 77)
        assert np.isfinite(temp).all()
        # Compare with the production inputs on both UTC offsets and at both ends.
        for i in [0, 100, 235, -1]:
            _, future, _, _ = inputs(model, arm, int(issue[i]))
            expected = future[:, 1 + model["fields"].index(field), 15:63].T
            np.testing.assert_array_equal(temp[i], expected)
        frame.loc[frame.eligible, column] = temp.mean((1, 2), dtype=float)
        del model
    frame["day"] = frame.day.dt.strftime("%Y-%m-%d")
    frame["issue_local"] = frame.issue_local.dt.strftime(TIME)
    return frame


def example(a):
    """Recover the existing anonymous example without serialising the roster link."""
    old = pd.read_csv(OLD_WEEK)
    times = pd.to_datetime(a["wall"])
    slots = times.get_indexer(pd.to_datetime(old.start_local))
    assert (slots >= 0).all()
    same = np.isclose(a["y"][slots], old.observed_kwh.to_numpy()[:, None], rtol=0, atol=1e-5).all(0)
    (site,) = np.flatnonzero(same)
    b = times.get_loc(ISSUE)
    assert b in a["anchors"] and a["ok"][b, site] and a["service"][site] == 1
    native = RAM / "native/large" / str(b) / "00.npz"
    revision, p = schema("large")
    assert len(p) == 103 and p[51] == 0.5
    if native.is_file():
        with np.load(native) as f:
            assert f["origin"].item() == b and f["revision"].item() == revision
            np.testing.assert_array_equal(f["p"], p)
            assert f["q"].shape == (77, H, 103)
            q = f["q"][site, :336].astype(float)
    else:
        # Permit a later local redraw after validated native files leave the RAM cache.
        saved = pd.read_csv(PRIVATE / "fig1_quantiles.csv", float_precision="round_trip")
        np.testing.assert_array_equal(saved.level, np.tile(p, 336))
        np.testing.assert_array_equal(
            saved.start_local, np.repeat(times[b : b + 336].strftime(TIME), 103)
        )
        q = saved.quantile_kwh.to_numpy().reshape(336, 103)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    hist = times.get_loc(pd.Timestamp("2025-10-04"))
    idx = np.arange(hist, b + 336)
    assert b - hist == 129 and np.all(np.diff(a["utc"][idx]) == HALF)
    y = a["y"][idx, site].astype(float)
    assert np.isfinite(y).all()
    truth = y[-336:]
    week = pd.DataFrame(
        dict(
            start_local=times[idx].strftime(TIME),
            end_local=times[idx + 1].strftime(TIME),
            role=np.where(idx < b, "history", "target"),
            lead_end_h=np.where(idx < b, np.nan, (idx + 1 - b) / 2),
            observed_kwh=y,
        )
    )
    target = week.role.eq("target")
    for prob in [10, 25, 50, 75, 90]:
        (col,) = np.flatnonzero(p == prob / 100)
        week.loc[target, f"q{prob}_kwh"] = q[:, col]
    score = np.array([exact(x, p, obs, obs)[0] for x, obs in zip(q, truth, strict=True)])
    week.loc[target, "crps103_kwh"] = score
    inside = (week.q10_kwh <= week.observed_kwh) & (week.observed_kwh <= week.q90_kwh)
    week.loc[target, "inside_80"] = inside[target].astype(int)
    assert inside.sum() == 301 and week.lead_end_h.iloc[-1] == 168
    check = RAM / "cadence_scores/large" / str(b) / "00.npz"
    if check.is_file():
        with np.load(check) as f:
            np.testing.assert_array_equal(f["split"], a["split"])
            np.testing.assert_allclose(f["crps"][site] * a["scale"][site], score, atol=2e-6)
            np.testing.assert_array_equal((f["covered"][site] & 2) != 0, inside[target])
    quantiles = pd.DataFrame(
        dict(
            start_local=np.repeat(times[b : b + 336].strftime(TIME), len(p)),
            level=np.tile(p, 336),
            quantile_kwh=q.ravel(),
        )
    )
    glyph = quantiles.loc[quantiles.start_local.isin(GLYPHS.strftime(TIME))].merge(
        week[["start_local", "observed_kwh", "inside_80", "crps103_kwh", "lead_end_h"]],
        on="start_local",
        validate="many_to_one",
    )
    assert len(glyph) == 206 and glyph.inside_80[::103].tolist() == [1, 0]
    print("Week CRPS in kWh", score.mean(), "inside", int(inside.sum()), "of 336")
    print("Glyph CRPS in kWh", glyph.crps103_kwh[::103].to_list())
    return week, glyph, quantiles


def write(folder: Path, tag, frame):
    path = folder / f"fig1_{tag}.csv"
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.chmod(0o600 if folder == PRIVATE else 0o644)
    temporary.replace(path)
    print(path.name, len(frame), "rows")


def main():
    os.umask(0o077)
    a = load("main")
    split, bars, hol = timeline(a, load("visit"))
    weather = weather_controls(a)
    week, glyph, quantiles = example(a)
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert PRIVATE.stat().st_mode & 0o077 == 0
    write(PRIVATE, "quantiles", quantiles)
    write(PRIVATE, "example_week", week)
    write(PRIVATE, "verification_halfhour", glyph)
    os.umask(0o022)
    PUBLIC.mkdir(mode=0o755, parents=True, exist_ok=True)
    write(PUBLIC, "periods", split)
    write(PUBLIC, "coverage", bars)
    write(PUBLIC, "holidays", hol)
    write(PUBLIC, "temperature_inputs", weather)


if __name__ == "__main__":
    main()
