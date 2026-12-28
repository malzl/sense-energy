"""Private, forward-only EMOS temperature inputs at the original six-hour ECMWF knots."""

import os

import numpy as np
import pandas as pd
from grid import DATA, PANEL, PRIV, load, save
from scipy.special import ndtr
from stream import DAYS, grid
from weather_coupling import emos
from weather_pair import BASE

OUTPUT = PRIV.parent / "recalibration"
BANDS = (0, 24, 48, 96, 144, 192, 234)


def station(visit):
    roster = pd.read_csv(
        (PANEL.parent / "hospital_forecast/mobility" if visit else PANEL) / "roster.csv"
    )
    if not visit:
        roster = roster.sort_values("j")
    temp = pd.concat(
        [
            pd.read_parquet(f, columns=list(roster.site))
            for f in sorted((DATA / "interim/thermal").glob("observed_temp_20*.parquet"))
        ]
    )
    assert temp.index.is_unique and list(temp.columns) == list(roster.site)
    return temp


def distance(a, visit):
    xy, inv = grid()
    cells = xy[inv[77:] if visit else inv[:77]] + [128, 704]
    grid_deg = cells * [-0.25, 0.25] + [90, -180]
    assert np.abs(a["coords"] - grid_deg).max() <= 0.125001
    u, v = np.deg2rad(a["coords"]), np.deg2rad(grid_deg)
    h = np.sin((u - v) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h[:, 0] + np.cos(u[:, 0]) * np.cos(v[:, 0]) * h[:, 1])), len(
        np.unique(cells, axis=0)
    )


def prepare(panel):
    a = load(panel)
    visit = panel == "visit"
    km, cells = distance(a, visit)
    with np.load(PRIV / f"{panel}_weather.npz") as f:
        control, mean, sd = f["temp"], f["temp_mean"], f["temp_sd"]
    n = len(km)
    assert mean.shape == (len(DAYS), n, 39)
    hours = np.arange(39) * 6
    init = DAYS.to_numpy("datetime64[ns]")
    valid = init[:, None] + hours.astype("timedelta64[h]")[None, :]
    dates = pd.to_datetime(valid.ravel(), utc=True)
    truth = station(visit).reindex(dates).to_numpy().reshape(len(init), 39, n).transpose(0, 2, 1)
    target = dates.dayofyear.to_numpy().reshape(valid.shape) * 2 * np.pi / 365.25
    # Training labels must have ended at least 30 days before the first run in the group.
    cut = a["split"][1] // 48
    steps = np.r_[np.arange(0, cut, 91), cut, len(init)]
    mu = mean.copy()
    sigma = sd.copy()
    audit = []
    labels = valid.astype("datetime64[D]")
    for lo, hi in zip(steps[:-1], steps[1:], strict=True):
        cutoff = init[lo] - np.timedelta64(30, "D")
        if lo < 91:
            continue
        for start, end in zip(BANDS[:-1], BANDS[1:], strict=True):
            select = (hours >= start) & (hours < end)
            train = (valid < cutoff) & select[None, :]
            pred = ((init[:, None] >= init[lo]) & (init[:, None] <= init[hi - 1])) & select[None, :]
            assert valid[train].max() < cutoff and not np.any(train & pred)
            indices = np.where(pred)
            for j in range(n):
                ok = train & np.isfinite(truth[:, j])
                if ok.sum() < 120:
                    continue

                def design(mask, j=j, annual=lo >= 395):
                    day, lead = np.where(mask)
                    phase = hours[lead] * np.pi / 12
                    return np.column_stack(
                        (
                            mean[day, j, lead],
                            sd[day, j, lead],
                            control[day, j, lead],
                            np.cos(phase),
                            np.sin(phase),
                            np.sin(target[mask]) * annual,
                            np.cos(target[mask]) * annual,
                        )
                    )

                X = design(pred)
                _, theta = emos(design(ok), truth[:, j][ok].astype(float), X)
                a0, b0, *_ = theta
                loc = a0 + b0 * X[:, 0] + X[:, 3:] @ theta[2:-2]
                spread = np.sqrt(theta[-2] + theta[-1] * X[:, 1] ** 2)
                mu[indices[0], j, indices[1]] = loc
                sigma[indices[0], j, indices[1]] = spread
                audit.append(
                    [lo, hi, start, j, int(ok.sum()), int(np.max(labels[ok]).astype(int)), *theta]
                )
        print(panel, "runs", lo, hi, "fits", len(audit), flush=True)
    assert np.isfinite(mu).all() and np.isfinite(sigma).all() and sigma.min() > 0
    print(panel, "ranges", mu.min(), mu.max(), sigma.min(), sigma.max())
    assert np.max(np.abs(mu)) < 65 and np.max(sigma) < 20
    # Exclude cases outside the reporting period, even at future forecast leads.
    start, stop = a["split"][-2:] // 48
    mask = (
        (valid >= init[start])
        & (valid < init[0] + np.timedelta64(int(stop), "D"))
        & (init[:, None] >= init[start - 2])
    )
    stats = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
        s = mask & (hours >= lo) & (hours < hi)

        def take(x, s=s):
            return x.transpose(0, 2, 1)[s].astype(float)

        y = take(truth)
        row = dict(
            panel=panel,
            sites=n,
            cells=cells,
            median_km=np.median(km),
            max_km=km.max(),
            start_hour=lo,
            end_hour=hi - 6,
            cases=int(np.isfinite(y).sum()),
        )
        for name, c, r in [("ensemble", mean, sd), ("emos", mu, sigma)]:
            z = (y - take(c)) / take(r)
            loss = take(r) * (
                z * (2 * ndtr(z) - 1)
                + np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z)
                - 1 / np.sqrt(np.pi)
            )
            row[name + "_gaussian_crps"] = np.nanmean(np.nanmean(loss, axis=0))
            row[name + "_bias"] = np.nanmean(np.nanmean(take(c) - y, axis=0))
        stats.append(row)
    save(
        BASE / (panel + "_emos.npz"),
        temp=mu,
        temp_mean=mu,
        temp_sd=sigma,
        audit=np.array(audit),
        km=km,
        split=a["split"],
    )
    return stats


def apply(a, panel, frozen=False):
    """Apply a local copy. No changes to the control runs or their results."""
    with np.load(BASE / (panel + "_emos.npz")) as f:
        np.testing.assert_array_equal(f["split"], a["split"])
        if frozen:
            from frozen import values

            assert "temp" in a["fields"]
            a["cov"]["temp"] = f["temp"]
            a["past"]["temp"] = values(a, "temp", np.arange(len(a["wall"])), a["runs"])
        else:
            for k in ("temp", "temp_mean", "temp_sd"):
                a["ifs"][k] = f[k]
                a["w"][k] = a["ifs"][k]
    return a


if __name__ == "__main__":
    os.umask(0o077)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = prepare("main") + prepare("visit")
    pd.DataFrame(rows).to_csv(OUTPUT / "site_weather.csv", index=False)
