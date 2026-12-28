"""Read-only checks on split boundaries, forecast inputs and fresh evaluation masks.

Run with .venv/bin/python code/scripts/hospital_rolling/audit_time.py from the repository root.
The fixed-issue comparison in the original article and the rolling study have
different clock exclusions. This script reports both without changing either.
"""

import numpy as np
import pandas as pd
from features import visit_days
from frozen import inputs, setup, values
from grid import HALF, PANEL, load
from models import sample
from periods import period_panel

# Local dates including both endpoints. The rolling test starts two months
# earlier than the original article. The visit-count dates are unchanged.
DATES = {
    "main": ["2023-06-01", "2025-01-30", "2025-02-01", "2025-03-30", "2025-04-01", "2026-05-08"],
    "visit": ["2024-04-01", "2024-09-29", "2024-10-01", "2024-10-30", "2024-11-01", "2024-12-31"],
}


def windows(a, name):
    wall = pd.to_datetime(a["wall"])
    bounds = a["split"].copy()
    bounds[1::2] -= 1
    np.testing.assert_array_equal(wall[bounds].strftime("%Y-%m-%d"), DATES[name])
    assert (a["split"] % 48 == 0).all()
    tr, te, val, ve, start, stop = a["split"]
    assert te < val - 15 and ve < start - 15
    observed = a["y"][tr:te]
    np.testing.assert_array_equal(a["scale"], np.nanmean(observed.astype(float), axis=0))
    if name == "main":
        assert (np.isfinite(observed).mean(0) >= 0.85).all()
        assert (np.nanmedian(observed, axis=0) > 0).all()
    for label, first, last, size, seed in (
        ("fit", tr, te, 320000, 20261),
        ("validation", val, ve, 220000, 20262),
    ):
        u, j, t = sample(a, first, last, size, seed)
        assert np.all((first <= u) & (u <= t) & (t < last))
        assert np.all(a["ok"][u, j] & np.isfinite(a["y"][t, j]))
        assert np.all(a["utc"][t] - a["utc"][u] == (t - u) * HALF)
        print(
            name,
            label,
            "nominal",
            wall[first].date(),
            wall[last - 1].date(),
            "sampled targets",
            wall[t.min()],
            wall[t.max()],
            "active dates",
            len(np.unique(t // 48)),
            "rows",
            len(t),
        )
    nominal = np.arange(start - 15, stop - 47, 48)
    # Check clock dates against UK time-zone rules independently of the stored flag.
    midnights = pd.date_range(wall[0], periods=len(wall) // 48 + 1, tz="Europe/London")
    changes = np.diff(midnights.asi8) != 48 * HALF
    np.testing.assert_array_equal(a["clock_change"], np.repeat(changes, 48))
    allowed = ~changes[nominal // 48] & ~changes[nominal // 48 + 1]
    np.testing.assert_array_equal(a["anchors"], nominal[allowed])
    print(name, "omitted 16:30 issues", wall[nominal[~allowed]].strftime("%Y-%m-%d").tolist())


def check_issues(a, label):
    wall = pd.to_datetime(a["wall"])
    start, stop = a["split"][-2:]
    valid = np.isfinite(a["y"])
    count = np.vstack([np.zeros((1, valid.shape[1]), int), valid.cumsum(axis=0)])
    for stride in (12,) if "test_split" in a else (48, 24, 12):
        u = (a["anchors"][:, None] + np.arange(0, 48, stride)).ravel()
        # A reading labelled u-1 ends at u. The first target carries label u.
        assert np.all(a["utc"][u] - a["utc"][u - 1] == HALF)
        eligible = (u[:, None] >= 336) & (count[u] - count[(u - 336).clip(min=0)] >= 269)
        eligible &= count[u] > count[(u - 48).clip(min=0)]
        np.testing.assert_array_equal(a["ok"][u], eligible)
        # Most recent 00 UTC run whose assumed 08 UTC publication has elapsed.
        slots = (a["utc"][u] - a["wall"][0]) // HALF
        runs = (slots - 16) // 48
        assert np.all((runs >= 0) & (slots >= 48 * runs + 16) & (slots < 48 * runs + 64))
        assert np.all(slots + 383 - 48 * runs <= 228 * 2)
        idx = u[:, None] + np.arange(336)
        t = idx.clip(max=stop - 1)
        keep = (idx >= start) & (idx < stop) & (a["clock"][t] == a["clock"][u - 1, None])
        assert np.all((a["utc"][t] - a["utc"][u, None] == HALF * np.arange(336))[keep])
        scored = (valid[t] & keep[..., None] & eligible[:, None]).sum()
        print(
            label,
            stride // 2,
            "h",
            len(u),
            "issues",
            wall[u[0]],
            wall[u[-1]],
            scored,
            "eligible targets",
        )
        if stride == 48:
            target = u[:, None] + np.arange(15, 63)
            assert (target < stop).all() and (target >= start).all()
            print(
                label,
                "calendar day 1",
                (valid[target] & eligible[:, None]).sum(),
                "eligible targets",
            )


def check_v2(a):
    cases = pd.read_parquet(
        PANEL / "cases/d01.parquet",
        columns=["split", "first", "last", "j", "clock_change", "eligible", "observed"],
    )
    test = cases[cases.split.eq("test") & cases.eligible & ~cases.clock_change]
    u = test["last"].to_numpy() + 1
    np.testing.assert_array_equal(u + 15, test["first"])
    assert np.all(a["ok"][u, test.j])
    common = np.isin(u, a["anchors"])
    print(
        "original day 1",
        test.observed.sum(),
        "scores, omitted by rolling",
        test.observed[~common].sum(),
    )
    assert test.observed.sum() == 1199016
    assert test.observed[common].sum() == 1191833
    # Moving meter cleaning to the end of estimation changes just one reading.
    with np.load(PANEL / "panel.npz") as original:
        for field in ("y", "hist"):
            changed, _ = np.where(
                ~np.isclose(a[field], original[field], equal_nan=True, atol=0, rtol=0)
            )
            np.testing.assert_array_equal(
                a["wall"][changed], [pd.Timestamp("2026-01-06 12:00").value]
            )
    print("Verified single corrected meter observation and single history change.")


def check_inputs():
    # A dummy monotone counter verifies the publication lag even for missing records.
    a = load("visit")
    a["visits"] = np.arange(len(a["visits"]))[:, None]
    u = np.arange(a["split"][0], a["split"][-1])
    for stale in (False, True):
        k = "stale" if stale else "visits"
        latest = values(a, k, u - 1, None)[:, 0]
        for offset in (0, 48, 335, 383):
            recent, weekly = visit_days(u, u + offset, stale)
            np.testing.assert_array_equal(recent, latest)
            assert np.all(((weekly - (u + offset) // 48) % 7 == 0) & (weekly <= recent))
            assert np.all((recent + 1 + 7 * int(stale)) * 48 + 33 <= u)
    # Final issue forecast must continue beyond the last meter timestamp.
    a = setup("temperature")
    origin = int(a["anchors"][-1] + 36)
    x, z, _, _ = inputs(a, "temperature", origin)
    np.testing.assert_array_equal(x[:, 0, -1], a["hist"][origin - 1])
    assert np.isnan(z[:, 0]).all()
    step = a["slotutc"][origin] - 48 * a["runs"][origin] + np.arange(z.shape[2])
    wx = a["cov"]["temp"][a["runs"][origin]]
    expected = np.stack([np.interp(step, np.arange(len(row)) * 12, row) for row in wx])
    np.testing.assert_allclose(z[:, 1 + a["fields"].index("temp")], expected, atol=1e-5)
    print("Verified 16:30 visit release, last meter interval and end-of-record weather.")


if __name__ == "__main__":
    for key in DATES:
        panel = load(key)
        windows(panel, key)
        check_issues(panel, key)
        if key == "main":
            check_v2(panel)
        full = period_panel(key == "visit")
        np.testing.assert_array_equal(full["scale"], panel["scale"])
        check_issues(full, key + " full")
    check_inputs()
