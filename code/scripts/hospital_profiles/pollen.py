"""Align regional pollen forecasts to sites locally. Export aggregate statistics only."""

from zipfile import ZipFile

import netCDF4 as nc
import numpy as np
import pandas as pd
from cams_geo import check_grid
from cohort import DATA, OUT, cohort
from lag_observed import observations
from linked import ATTRIBUTION
from threadpoolctl import threadpool_limits

DEST = OUT / "pollen"
SOURCE = DATA / "external/weather/cams_pollen"
FIELDS = {"gpg_conc": "grass", "bpg_conc": "birch"}
WINDOWS = [(0, 0), (1, 3), (4, 5), (6, 7)]


def read(d, r, partial=False, return_indices=False):
    fields = {k: np.full((len(d), len(r)), np.nan) for k in FIELDS.values()}
    runs = 0
    hours = 0
    for year in [2024, 2025]:
        for month in range(3, 9):
            dates = pd.date_range(f"{year}-{month:02d}-01", periods=1)
            dates = pd.date_range(dates[0], periods=dates[0].days_in_month)
            path = SOURCE / f"{dates[0].date()}_{dates[-1].date()}.zip"
            if partial and not path.exists():
                continue
            with ZipFile(path) as z:
                assert len(z.namelist()) == len(dates)
                for run in dates:
                    day = run + pd.offsets.Day(1)
                    loc = d.get_loc(day)
                    # Use 23/24 h or 24/25 h from UTC, determined by local midnight.
                    t0 = day.tz_localize("Europe/London").tz_convert("UTC")
                    t1 = (day + pd.offsets.Day(1)).tz_localize("Europe/London").tz_convert("UTC")
                    valid = pd.date_range(t0, t1, freq="h", inclusive="left")
                    wanted = ((valid - run.tz_localize("UTC")).total_seconds() / 3600).to_numpy()
                    key = f"ENS_FORECAST_{run.date()}.nc"
                    with nc.Dataset("forecast", memory=z.read(key)) as f:
                        assert run.strftime("%Y%m%d") in f.FORECAST
                        leads = np.array(f["time"][:])
                        np.testing.assert_array_equal(leads, np.arange(23, 48))
                        select = np.isin(leads, wanted)
                        assert select.sum() == len(wanted)
                        hours += select.sum()
                        lat = np.array(f["latitude"][:])
                        lon = np.array(f["longitude"][:])
                        if runs == 0:
                            ilat, ilon, unique = check_grid(r, lat, lon)
                            first_lat, first_lon = lat, lon
                        else:
                            np.testing.assert_array_equal(lat, first_lat)
                            np.testing.assert_array_equal(lon, first_lon)
                        runs += 1
                        for code, k in FIELDS.items():
                            assert f[code].units == "grains/m3"
                            val = f[code][:][:, 0, ilat, ilon][select]
                            assert (
                                val.shape == (len(wanted), len(r))
                                and not np.ma.getmaskarray(val).any()
                            )
                            assert np.isfinite(val).all() and val.min() >= -1e-4
                            fields[k][loc] = np.mean(np.maximum(val, 0), 0)
    assert runs > 0
    print(runs, "runs,", hours, "valid hours,", len(unique), "distinct grid cells")
    if return_indices:
        return fields, len(unique), unique
    return fields, len(unique)


def attach(d, fields):
    df = observations()
    take = d.get_indexer(df.day)
    for k, v in fields.items():
        for lo, hi in WINDOWS:
            w = np.stack([v[take - lag, df.j.to_numpy()] for lag in range(lo, hi + 1)])
            df[f"{k}_{lo}_{hi}"] = np.log2(1 + w.mean(0))
    return df.dropna(
        subset=[f"{k}_6_7" for k in fields]
        + [f"{k}_0_0" for k in fields]
        + [f"{k}_1_3" for k in fields]
        + [f"{k}_4_5" for k in fields]
    )


def analyse(df, name, metric):
    c = df.loc[df[metric].notna() & ~df.holiday & df.weekday.lt(5)].copy()
    # Focus on ordinary weekdays. Remove same-site weekday × year-month means.
    g = [c.j, c.day.dt.to_period("M"), c.weekday]
    c = c[c.groupby(g)[metric].transform("size") >= 2].reset_index(drop=True)
    t = c.t_mean_0
    controls = np.column_stack(
        [
            t,
            t**2,
            np.maximum(0, t - 18),
            c.solar_kwh_m2_0,
            c.wind_mean_0,
            c.rh_mean_0,
            np.log1p(c.rain_mm_0),
            *[c[f"t_mean_{lag}"] for lag in [1, 2, 3]],
            *[np.log1p(c[f"rain_mm_{lag}"]) for lag in [1, 2, 3]],
        ]
    )
    y = 100 * (c[metric] / c.groupby("j")[metric].transform("mean") - 1)
    names = [f"{k}_{lo}_{hi}" for k in FIELDS.values() for lo, hi in WINDOWS]
    x = pd.DataFrame(np.column_stack([y, c[names], controls]))
    g = [c.j, c.day.dt.to_period("M"), c.weekday]
    z = (x - x.groupby(g).transform("mean")).to_numpy()
    n = len(names)
    grams = []
    blocks = (c.day.dt.year - 2024) * 32 + (c.day.dt.dayofyear // 14)
    block_ids, ix = np.unique(blocks, return_inverse=True)
    block_grams = np.zeros((len(block_ids), 1 + n, 1 + n))
    identities = []
    for idx in c.groupby("j").indices.values():
        u = z[idx, : 1 + n]
        t = z[idx, 1 + n :]
        residual = u - t @ np.linalg.lstsq(t, u, rcond=1e-10)[0]
        identities.append(c.trust.iloc[idx[0]])
        grams.append(residual.T @ residual / len(residual))
        for b in np.unique(ix[idx]):
            rr = residual[ix[idx] == b]
            block_grams[b] += rr.T @ rr / len(residual)
    grams = np.array(grams)
    trust = np.array(identities)

    def solve(g):
        return np.linalg.solve(g[1:, 1:], g[1:, 0])

    full = grams.sum(0)
    assert np.linalg.matrix_rank(full[1:, 1:]) == n
    beta = solve(full)
    lo = np.stack([solve(grams[trust != k].sum(0)) for k in np.unique(trust)])
    scores = block_grams[:, 1:, 0] - block_grams[:, 1:, 1:] @ beta
    delta = np.linalg.solve(full[1:, 1:], scores.T)
    se = np.sqrt((delta**2).sum(1) * len(scores) / (len(scores) - 1))
    return [
        dict(
            group=name,
            outcome=metric,
            sites=c.j.nunique(),
            dates=c.day.nunique(),
            days=len(c),
            blocks=len(scores),
            species=k.split("_")[0],
            from_lag=k.split("_")[1],
            to_lag=k.split("_")[2],
            estimate=beta[i],
            approx_low=beta[i] - 1.96 * se[i],
            approx_high=beta[i] + 1.96 * se[i],
            omit_trust_min=lo[:, i].min(),
            omit_trust_max=lo[:, i].max(),
        )
        for i, k in enumerate(names)
    ]


def run():
    DEST.mkdir(exist_ok=True, parents=True)
    d, r, y, h, cc = cohort()
    fields, n = read(d, r)
    rows = []
    for k, val in fields.items():
        for m in d[np.isfinite(val[:, 0])].to_period("M").unique():
            mask = (d.to_period("M") == m) & np.isfinite(val[:, 0])
            sample = val[mask]
            rows.append(
                dict(
                    species=k,
                    month=str(m),
                    dates=mask.sum(),
                    sites=sample.shape[1],
                    cells=n,
                    matched_days=np.isfinite(y[mask]).all(1)[~cc[mask]].sum(),
                    median=np.median(sample),
                    p90=np.quantile(sample, 0.9),
                    maximum=sample.max(),
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "coverage.csv", index=False, float_format="%.8g")
    df = attach(d, fields)
    rows = []
    for grp, x, var in [
        ("all", df, "imports"),
        ("acute", df[df.acute], "imports"),
        ("linked", df[df.visits.notna()], "imports"),
        ("linked", df, "visits"),
    ]:
        rows.extend(analyse(x, grp, var))
    result = pd.DataFrame(rows)
    result["attribution"] = ATTRIBUTION
    result.to_csv(DEST / "associations.csv", index=False, float_format="%.8g")
    print(result.drop(columns="attribution").round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
