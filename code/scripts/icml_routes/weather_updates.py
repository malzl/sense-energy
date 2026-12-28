"""Exploratory paired weather runs at the same valid time. Print aggregates only.

Contains ECMWF open data. Uses local GHCNh and private IFS site extracts.
Dates are UTC throughout. Run in the project root. No network or GPU needed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
from scipy.special import ndtr

DATA = Path("code/data")
OBS = DATA / "external/ghcnh"
WEATHER = DATA / "external/weather"
LAT = np.arange(55, 49.99, -0.25)
LON = np.arange(-5, 2.01, 0.25)
LEADS = [24, 36, 48]
STEPS = np.array([12, *LEADS])
PF = np.arange(1, 51)


def cell(lat, lon):
    return abs(LAT - lat).argmin(), abs(LON - lon).argmin()


def readings(station):
    data = []
    for year in range(2024, 2027):
        path = OBS / "native" / f"GHCNh_{station}_{year}.parquet"
        if not path.exists():
            continue
        x = pd.read_parquet(
            path,
            columns=["DATE", "temperature", "temperature_Source_Code", "temperature_Quality_Code"],
        )
        source, flag = x.temperature_Source_Code, x.temperature_Quality_Code
        ok = (
            (source.isin(["220", "221", "222", "223", "347", "348"]) & flag.eq("1"))
            | (
                source.isin(["313", "314", "315", "322", "335", "343", "344", "346"])
                & flag.isin(["1", "5"])
            )
            | (source.eq("412") & flag.isna())
        )
        t = pd.to_datetime(x.DATE, utc=True).dt.tz_localize(None)
        x = x.loc[ok & x.temperature.between(-50, 55) & t.eq(t.dt.floor("12h"))]
        data.append(x.temperature.set_axis(t.loc[x.index]))
    return pd.concat(data).groupby(level=0).mean() if data else pd.Series(dtype=float)


def station_panel():
    geo = pd.read_parquet(DATA / "geo/sites_geo.parquet").dropna(subset=["latitude", "longitude"])
    sites = {}
    for row in geo.itertuples():
        if LAT.min() <= row.latitude <= LAT.max() and LON.min() <= row.longitude <= LON.max():
            sites.setdefault(cell(row.latitude, row.longitude), row.site_code)
    chosen = {}
    for row in pd.read_csv(OBS / "stations.csv").itertuples():
        ij = cell(row.lat, row.lon)
        i, j = ij
        if ij not in sites or max(abs(LAT[i] - row.lat), abs(LON[j] - row.lon)) > 0.125:
            continue
        z = readings(row.station)
        if z.empty or (z.index < pd.Timestamp("2025-01-01")).sum() < 100:
            continue
        dist = np.hypot(LAT[i] - row.lat, np.cos(np.radians(row.lat)) * (LON[j] - row.lon))
        if ij not in chosen or dist < chosen[ij][0]:
            chosen[ij] = dist, z
    cells = sorted(chosen)
    obs = pd.concat([chosen[key][1] for key in cells], axis=1, ignore_index=True)
    return cells, [sites[key] for key in cells], obs


def read_ifs(path, sites, run):
    tab = pq.read_table(
        path,
        columns=["step_hours", "site_code", "member", "t2m", "run_time", "valid_time", "grid"],
        read_dictionary=["site_code", "grid"],
        use_threads=False,
    )
    assert tab["grid"].unique().to_pylist() == ["0p25"]
    assert tab["run_time"].unique().to_pylist() == [run.tz_localize("UTC")]
    step = tab["step_hours"].to_numpy()
    np.testing.assert_array_equal(
        tab["valid_time"].to_numpy(), run.to_datetime64() + step.astype("timedelta64[h]")
    )
    # Select by keys. Exclude the deterministic control throughout.
    codes = tab["site_code"].combine_chunks()
    index = pd.Index(sites).get_indexer(codes.dictionary.to_pylist())[codes.indices.to_numpy()]
    number = tab["member"].to_numpy()
    keep = (index >= 0) & (number > 0) & np.isin(step, STEPS)
    out = np.full((len(STEPS), len(sites), len(PF)), np.nan)
    out[np.searchsorted(STEPS, step[keep]), index[keep], number[keep] - 1] = tab["t2m"].to_numpy()[
        keep
    ]
    assert np.isfinite(out).sum() == np.isfinite(tab["t2m"].to_numpy()[keep]).sum()
    return out


def read_aifs(path, cells, run):
    with xr.open_dataset(path) as a:
        assert a.run_time.to_numpy() == run.to_datetime64()
        np.testing.assert_array_equal(a.latitude, LAT)
        np.testing.assert_array_equal(a.longitude, LON)
        x = (
            a.t2m.sel(number=PF, step=STEPS.astype("timedelta64[h]"))
            .transpose("step", "number", "latitude", "longitude")
            .to_numpy()
        )
    i, j = np.array(cells).T
    return x[:, :, i, j].transpose(0, 2, 1).astype(float)


def paired_runs(system, cells, sites, obs):
    paths = (
        (WEATHER / "ifs_ens/sites").glob("*.parquet")
        if system == "IFS"
        else (WEATHER / "aifs_ens").glob("*.nc")
    )
    forecasts = {}
    for path in sorted(paths):
        if path.name < "20240301":
            continue
        run = pd.to_datetime(path.stem, format="%Y%m%dT%Hz").as_unit("ns")
        t = read_ifs(path, sites, run) if system == "IFS" else read_aifs(path, cells, run)
        forecasts[run] = t - 273.15
    parts = []
    pairs = 0
    for run, x in forecasts.items():
        later = run + pd.Timedelta(hours=12)
        if later not in forecasts:
            continue
        pairs += 1
        for k, lead in enumerate(LEADS):
            valid = run + pd.Timedelta(hours=lead)
            assert valid == later + pd.Timedelta(hours=int(STEPS[k]))
            if valid not in obs.index:
                continue
            y = obs.loc[valid].to_numpy()
            early, late = x[k + 1], forecasts[later][k]
            ok = np.isfinite(y) & np.isfinite(early).all(1) & np.isfinite(late).all(1)
            if ok.any():
                parts.append(
                    (
                        np.full(ok.sum(), valid.to_datetime64(), dtype="datetime64[ns]"),
                        np.full(ok.sum(), lead),
                        np.where(ok)[0],
                        y[ok],
                        early[ok],
                        late[ok],
                    )
                )
    date, lead, station, y, x, z = [np.concatenate(a) for a in zip(*parts, strict=True)]
    assert np.all((x > -60) & (x < 60)) and np.all((z > -60) & (z < 60))
    print(system, len(forecasts), "runs,", pairs, "paired,", len(cells), "eligible cells")
    return (
        pd.DataFrame(
            dict(
                valid=date,
                lead=lead,
                station=station,
                y=y,
                m=x.mean(1),
                s=x.std(1, ddof=1),
                late=z.mean(1),
                ls=z.std(1, ddof=1),
            )
        ),
        x,
        z,
    )


def splits():
    cells, sites, obs = station_panel()
    start, end = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-05")
    for system in ("IFS", "AIFS"):
        df, x, z = paired_runs(system, cells, sites, obs)
        df["group"] = df.lead + df.valid.dt.hour / 24
        buckets = (
            [("fit", df.valid < start), ("IFS", df.valid >= end)]
            if system == "IFS"
            else [("AIFS", df.valid >= end)]
        )
        for label, idx in buckets:
            d = df.loc[idx].reset_index(drop=True)
            assert not d.duplicated(["valid", "lead", "station"]).any()
            print(
                label,
                len(d),
                "pairs,",
                d.station.nunique(),
                "stations,",
                d.valid.nunique(),
                "valid times",
                d.valid.min(),
                d.valid.max(),
                flush=True,
            )
            yield label, d, x[idx], z[idx]


def crps(error, sd):
    z = error / sd
    return error * (2 * ndtr(z) - 1) + sd * (
        np.sqrt(2 / np.pi) * np.exp(-z * z / 2) - 1 / np.sqrt(np.pi)
    )


def interval(d, base, candidate):
    # Per-case relative reduction. Calendar blocks shared across sites and leads.
    week = ((d.valid.dt.normalize() - d.valid.min().normalize()).dt.days // 7).to_numpy()
    a, b = (np.bincount(week, weights=loss) for loss in (base, candidate))
    w = np.random.default_rng(20261225).exponential(size=(3999, len(a)))
    lo, hi = np.quantile(100 * (1 - (w @ b) / (w @ a)), [0.025, 0.975])
    return f"{100 * (1 - b.sum() / a.sum()):+.3f}% [{lo:+.3f}, {hi:+.3f}]"


def revision(fit, d):
    # Learn the joint distribution of the next ensemble mean revision D and
    # verifying error E from the current issue. Use only IFS fitting cases.
    scores = pd.DataFrame(index=d.index)
    for group, g in d.groupby("group"):
        f = fit[fit.group == group]
        move = g.late - g.m
        error = g.y - g.m
        for bins in (1, 5):
            cuts = np.quantile(f.s, np.arange(1, bins) / bins)
            labels = np.searchsorted(cuts, f.s)
            labels_test = np.searchsorted(cuts, g.s)
            for i in range(bins):
                block = f[labels == i]
                idx = g.index[labels_test == i]
                a, b = block.late - block.m, block.y - block.m
                scores.loc[idx, f"revision{bins}"] = crps(move.loc[idx] - a.mean(), a.std())
                scores.loc[idx, f"early{bins}"] = crps(error.loc[idx] - b.mean(), b.std())
                if bins == 5:
                    beta = a.cov(b) / a.var()
                    scores.loc[idx, "slope"] = beta
                    for label, k in (("conditional", beta), ("unit", 1.0)):
                        residual = b - k * a
                        scores.loc[idx, label] = crps(
                            error.loc[idx] - k * move.loc[idx] - residual.mean(), residual.std()
                        )
                    # The next spread is only available after the update.
                    cuts2 = np.quantile(f.ls, np.arange(1, bins) / bins)
                    later = f[np.searchsorted(cuts2, f.ls) == i]
                    late_idx = g.index[np.searchsorted(cuts2, g.ls) == i]
                    late_error = later.y - later.late
                    scores.loc[late_idx, "late_only"] = crps(
                        g.loc[late_idx, "y"] - g.loc[late_idx, "late"] - late_error.mean(),
                        late_error.std(),
                    )
    assert np.isfinite(scores.to_numpy()).all()
    print("Mean scores (C except slope)", scores.mean().round(6).to_dict())
    for baseline, alternative in [
        ("revision1", "revision5"),
        ("early1", "early5"),
        ("early5", "conditional"),
        ("unit", "conditional"),
        ("late_only", "conditional"),
    ]:
        print(baseline, "to", alternative, interval(d, scores[baseline], scores[alternative]))
    for lead, q in d.groupby("lead"):
        print(lead, "to", lead - 12, scores.loc[q.index].mean().round(5).to_dict())


if __name__ == "__main__":
    for name, d, _x, _z in splits():
        if name == "fit":
            train = d
        else:
            revision(train, d)
