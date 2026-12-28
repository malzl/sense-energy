"""Distributions of daily mean, maximum and minimum demand from Chronos-3: 103 quantiles from 0.1% to 99.9%.

Chronos-3 predicts these three values of each calendar day directly, not from its half-hourly quantiles. Its quantiles cannot
cross (each one is the one before plus a positive step), so every forecast is a complete distribution. The scenario runs kept
these values. For the issued weather, they come from our own archive of the comparison (read-only, checksum tested).

    python daily_quantiles.py restore      writes RAM/daily/large_rich_issued.npz
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scenario_base import RAM, panel

FOLDER = RAM / "daily"
OUTCOMES = ["mean", "peak", "lowest"]


def percent(q):
    """Share of the mean demand of the site in %: daily sum -> mean of the 48 half-hours."""
    q = 100 * q.astype("f4")
    q[..., 0, :] /= 48
    return q


def get(a, model, name):
    """[issue, site, day, outcome, level], NaN where an issue was not run. None without data."""
    f = FOLDER / f"{model}_rich_{name}.npz"
    if f.exists():
        with np.load(f) as z:
            np.testing.assert_array_equal(z["issues"], a["anchors"])
            return percent(z["daily"])
    files = {int(f.stem): f for f in (RAM / "runs" / f"{model}_rich" / name).glob("*[0-9].npz")}
    if not files:
        return None
    out = np.full((len(a["anchors"]), 77, 7, 3, 103), np.nan, "f4")
    for i, b in enumerate(a["anchors"]):
        if int(b) in files:
            with np.load(files[int(b)]) as z:
                if "daily" not in z.files:
                    return None
                out[i] = z["daily"]
    return percent(out)


def days(a, field):
    """Mean of a [run, site, step] weather field over the seven complete calendar days after each issue."""
    out = np.full((len(a["anchors"]), 77, 7), np.nan, "f")
    for i, b in enumerate(a["anchors"]):
        run = a["runs"][b]
        step = a["slotutc"][b] - 48 * run + (-b) % 48 + np.arange(336)
        lo, w = step // 12, (step % 12) / 12
        hi = np.minimum(lo + 1, field.shape[2] - 1)
        z = field[run]
        out[i] = (z[:, lo] * (1 - w) + z[:, hi] * w).reshape(77, 7, 48).mean(-1)
    return out


def observed(a):
    """Measured mean, maximum and minimum of the same days, % of mean demand; NaN outside the test period or with gaps."""
    y = 100 * (a["y"] / a["scale"]).reshape(-1, 48, 77)
    x = np.stack([y.mean(1), y.max(1), y.min(1)], -1)
    x[a["clock_change"][::48]] = np.nan
    out = np.full((len(a["anchors"]), 77, 7, 3), np.nan, "f")
    for i, b in enumerate(a["anchors"]):
        first = (b + 47) // 48
        for k in range(7):
            d = first + k
            if 48 * d + 48 <= a["split"][-1] and a["clock"][48 * d + 47] == a["clock"][b - 1]:
                out[i, :, k] = np.where(a["ok"][b][:, None], x[d], np.nan)
    return out


def main():
    from forecast_store import connect, restore

    os.umask(0o077)
    a = panel()
    client, scope = connect()
    FOLDER.mkdir(exist_ok=True, mode=0o700)

    def one(b):
        f = restore(client, scope, "rich", int(b), 0)
        assert int(f["origin"]) == b
        return (f["daily"] / a["scale"][:, None, None, None]).astype("f2")

    with ThreadPoolExecutor(6) as pool:
        z = np.stack(list(pool.map(one, a["anchors"])))
    np.savez(FOLDER / "large_rich_issued.npz", daily=z, issues=a["anchors"])
    q = percent(z)
    print("restored", z.shape, "crossings", int((np.diff(q, axis=-1) < 0).sum()))
    # The same weather was run again for two issues.
    other = get(a, "large", "again")
    d = np.abs(other - q)
    print(
        "fresh runs: issues",
        int(np.isfinite(d).any((1, 2, 3, 4)).sum()),
        "largest difference",
        np.nanmax(d).round(2),
        "mean",
        np.nanmean(d).round(4),
        "% of mean demand",
    )


if __name__ == "__main__" and "restore" in sys.argv:
    main()
