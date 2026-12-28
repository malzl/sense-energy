"""Audit the local weather files against the 77-site electricity panel, without imputation.

Use the monthly TIGGE source extracts and individual IFS files. Previously concatenated
files are incomplete. No hospital identifier or location is written. The day-ahead rule
uses the 00 UTC run on the 16:30 local issue date, matching the electricity benchmark.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
WEATHER = ROOT / "code/data/external/weather"
INTERIM = ROOT / "code/data/interim"
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DEST = ROOT / "results/experiments/clinical_review/profiles"
HOUR_NS = 3_600_000_000_000
RUN = pd.date_range("2022-12-01", "2026-05-31 12:00", freq="12h", tz="UTC").as_unit("ns")
SITES = pd.Index(pd.read_csv(PANEL / "roster.csv").sort_values("j").site)
assert SITES.is_unique and len(SITES) == 77
KEYS = ["site_code", "run_time", "valid_time", "member", "step_hours"]
BASIC = ["t2m", "d2m", "u10", "v10", "tp"]
# Require temperature and dew point together to assess whether humidity can be derived.
GROUPS = {
    "temperature": ["t2m"],
    "humidity_inputs": ["d2m", "t2m"],
    "wind_inputs": ["u10", "v10"],
    "precipitation": ["tp"],
    "net_solar": ["ssr"],
    "downward_solar": ["ssrd"],
    "cloud": ["tcc"],
    "sunshine_duration": ["sund"],
}
SOURCES = {
    "TIGGE control": (1, 72, [*BASIC, "ssr", "tcc", "sund"]),
    "TIGGE perturbed": (10, 48, [*BASIC, "ssr", "tcc"]),
    "IFS Open Data": (51, 48, [*BASIC, "ssrd"]),
}


def source_runs(source):
    if source.startswith("TIGGE"):
        kind = source.split()[-1]
        return sorted((WEATHER / "tigge_ens" / (kind + "_forecast_sites")).glob("*.parquet"))
    return sorted((WEATHER / "ifs_ens/sites").glob("*T??z.parquet"))


def decode(source, path):
    nm, horizon, fields = SOURCES[source]
    header = pq.ParquetFile(path)
    cols = KEYS + [k for k in fields + ["grid"] if k in header.schema_arrow.names]
    raw = header.read(columns=cols, use_threads=False)
    site_idx = pc.index_in(raw["site_code"], value_set=pa.array(SITES))
    mask = pc.is_valid(site_idx)
    table = raw.filter(mask)
    j = pc.filter(site_idx, mask).to_numpy()
    step = table["step_hours"].to_numpy().astype(int)
    member = table["member"].to_numpy().astype(int) - (source == "TIGGE perturbed")
    runs, r = np.unique(table["run_time"].cast(pa.timestamp("ns")).to_numpy(), return_inverse=True)
    run_idx = RUN.get_indexer(pd.DatetimeIndex(runs, tz="UTC"))
    valid = table["valid_time"].cast(pa.timestamp("ns")).to_numpy()
    assert (run_idx >= 0).all() and (step % 6 == 0).all()
    assert np.array_equal(valid.astype("int64"), runs[r].astype("int64") + step * HOUR_NS)
    shape = (len(runs), len(SITES), horizon // 6 + 1, nm)
    idx = np.ravel_multi_index((r, j, step // 6, member), shape)
    assert np.bincount(idx).max() == 1
    grid = "TIGGE"
    if "grid" in cols:
        (grid,) = pc.unique(table["grid"]).to_pylist()
    good = {}
    for key in fields:
        a = np.zeros(shape, dtype=bool)
        if key in cols:
            x = table[key].to_numpy()
            a.ravel()[idx] = np.isfinite(x) & (np.abs(x) < 1e15)
            if key in ("t2m", "d2m"):
                a.ravel()[idx] &= (x > 180) & (x < 350)
        good[key] = a
    # Keep one flag per site, run, step, field, and requested member set.
    flags = {}
    for label, required in {
        **GROUPS,
        "weather_core": fields[:7] if source.startswith("TIGGE") else fields,
    }.items():
        if not set(required).issubset(fields):
            continue
        joint = np.logical_and.reduce([good[k] for k in required])
        flags[source, label] = joint.all(axis=3)
        if source == "IFS Open Data":
            flags[source + " control", label] = joint[:, :, :, 0]
            flags[source + " perturbed", label] = joint[:, :, :, 1:].all(axis=3)
    return run_idx, grid, flags


def case_bounds(lead):
    c = pd.read_parquet(PANEL / f"cases/d{lead:02d}.parquet")
    c = c[c.usable & c.eligible & ~c.clock_change & c.observed.gt(0)]
    day = pd.DatetimeIndex(c.day).as_unit("ns")
    # Convert the edges of each target UK day to hours since the 00 UTC run.
    start = day.tz_localize("Europe/London").tz_convert("UTC")
    end = (day + np.timedelta64(1, "D")).tz_localize("Europe/London").tz_convert("UTC")
    issue = pd.DatetimeIndex(c.issue).as_unit("ns").normalize().tz_localize("UTC")
    i = RUN.get_indexer(issue)
    assert (i >= 0).all() and (day - issue.tz_localize(None) == np.timedelta64(lead, "D")).all()
    lo = ((start - issue).total_seconds() // (6 * 3600)).astype(int)
    hi = np.ceil((end - issue).total_seconds() / (6 * 3600)).astype(int)
    assert np.array_equal(SITES[c.j.to_numpy()], c.site)
    return c, i, lo, hi


def forecasts():
    data, record = {}, []
    for source, (nm, horizon, _) in SOURCES.items():
        seen = np.zeros(len(RUN), dtype=bool)
        paths = source_runs(source)
        print(f"Scanning {len(paths)} files for {source}", flush=True)
        with ThreadPoolExecutor(max_workers=3 if nm == 51 else 2) as pool:
            for i, grid, flags in pool.map(lambda f, s=source: decode(s, f), paths):
                assert not seen[i].any()
                seen[i] = True
                record.extend(
                    dict(
                        source=source,
                        run_utc=t,
                        grid=grid,
                        members_requested=nm,
                        last_step_hours=horizon,
                    )
                    for t in RUN[i]
                )
                for k, arr in flags.items():
                    if k not in data:
                        data[k] = np.zeros((len(RUN), len(SITES), horizon // 6 + 1), dtype=bool)
                    data[k][i] = arr
    for (product, label), arr in list(data.items()):
        if product == "TIGGE perturbed":
            data["TIGGE 11", label] = arr & data["TIGGE control", label][:, :, : arr.shape[2]]
    runlog = pd.DataFrame(record)
    inventory = runlog.groupby(
        ["source", "grid", "members_requested", "last_step_hours"], as_index=False
    ).agg(
        first_run_utc=("run_utc", "min"), last_run_utc=("run_utc", "max"), runs=("run_utc", "size")
    )
    inventory["step_hours"] = 6
    inventory.to_csv(DEST / "weather_runs.csv", index=False)
    records, checks, by_month = [], [], []
    cases = {lead: case_bounds(lead) for lead in (1, 2)}
    for (product, label), good in data.items():
        # Positive steps avoid undefined zero-length accumulation fields at analysis time.
        present = good[:, :, 1:].any(axis=2)
        complete = good[:, :, 1:].all(axis=2)
        for h in (0, 12):
            sel = RUN.hour == h
            valid = RUN[sel & present.any(axis=1)]
            records.append(
                dict(
                    product=product,
                    field=label,
                    cycle_utc=h,
                    horizon_hours=(good.shape[2] - 1) * 6,
                    first_any=valid.min(),
                    last_any=valid.max(),
                    sites=present[sel].any(axis=0).sum(),
                    runs_any=len(valid),
                    runs_complete=complete[sel].all(axis=1).sum(),
                )
            )
        for lead in (1, 2):
            c, i, lo, hi = cases[lead]
            flags = good[i, c.j.to_numpy()]
            knot = np.arange(good.shape[2])[None, :]
            mask = (knot >= lo.to_numpy()[:, None]) & (knot <= hi.to_numpy()[:, None])
            ok = (~mask | flags).all(axis=1) & (hi.to_numpy() < good.shape[2])
            if (product, label) in [
                ("IFS Open Data", "downward_solar"),
                ("IFS Open Data", "weather_core"),
                ("TIGGE 11", "weather_core"),
                ("TIGGE control", "weather_core"),
            ]:
                for (split, month), ix in c.groupby(
                    ["split", c.day.dt.to_period("M")]
                ).indices.items():
                    sample = c.iloc[ix]
                    kept = sample.loc[ok[ix]]
                    by_month.append(
                        dict(
                            product=product,
                            field=label,
                            lead_day=lead,
                            split=split,
                            month=str(month),
                            possible_site_days=len(sample),
                            covered_site_days=len(kept),
                            possible_dates=sample.day.nunique(),
                            dates_with_any=kept.day.nunique(),
                        )
                    )
            for split, ix in c.groupby("split").indices.items():
                sample = c.iloc[ix]
                kept = sample.loc[ok[ix]]
                checks.append(
                    dict(
                        product=product,
                        field=label,
                        lead_day=lead,
                        split=split,
                        possible_site_days=len(sample),
                        covered_site_days=len(kept),
                        covered_sites=kept.j.nunique(),
                        possible_half_hours=sample.observed.sum(),
                        covered_half_hours=kept.observed.sum(),
                        possible_dates=sample.day.nunique(),
                        dates_with_any=kept.day.nunique(),
                        first_day=kept.day.min(),
                        last_day=kept.day.max(),
                    )
                )
    pd.DataFrame(by_month).to_csv(DEST / "weather_monthly.csv", index=False)
    # Forecast steps bracket the start/end of UK local target days. A 16:30 issue
    # uses the same date's 00 UTC cycle, rather than assuming release of the 12 UTC cycle.
    limits = []
    for lead in range(1, 8):
        stop = (lead + 1) * 24
        limits.append(
            dict(
                lead_day=lead,
                first_needed_summer_h=24 * lead - 6,
                first_needed_winter_h=24 * lead,
                last_needed_h=stop,
                tigge_control_to_h=72,
                tigge_11_to_h=48,
                ifs_open_to_h=48,
                additional_control_steps=max(0, (stop - 72) // 6),
                additional_ensemble_steps=max(0, (stop - 48) // 6),
            )
        )
    pd.DataFrame(limits).to_csv(DEST / "weather_horizons.csv", index=False)
    pd.DataFrame(records).to_csv(DEST / "weather_fields.csv", index=False)
    pd.DataFrame(checks).to_csv(DEST / "weather_cases.csv", index=False)


def observation_audit():
    allfields = [
        "t2m",
        "d2m",
        "u10",
        "v10",
        "tp",
        "ssrd",
        "tcc",
        "i10fg",
        "lcc",
        "sp",
        "sf",
        "strd",
    ]
    obs = {
        "ERA5": ("weather_reanalysis", 60, 1, allfields, "0.25 degrees"),
        "ERA5 EDA": ("weather_ensemble_members", 180, 10, allfields, "0.5 degrees"),
        "ERA5-Land": ("weather_land", 60, 1, ["t2m", "d2m", "sp"], "0.1 degrees"),
        "CERRA": ("cerra_sites", 180, 1, ["t2m", "rh2m"], "0.05 degrees"),
        "NOAA ISD": ("isd_site_hourly", 60, 1, ["t_c"], "Station"),
    }
    out = []
    with np.load(PANEL / "panel.npz") as p:
        days = pd.DatetimeIndex(p["day"]).normalize()
    left = days.min().tz_localize("Europe/London").tz_convert("UTC")
    right = (days.max() + np.timedelta64(1, "D")).tz_localize("Europe/London").tz_convert("UTC")

    def record(label, step, n, grid, fields, stamp, valid):
        slots = pd.date_range(left, right, inclusive="left", freq=f"{step}min")
        # No spatial information is exported. Reindexing counts absent hours as missing.
        ix = slots.get_indexer(stamp)
        covered = valid[ix >= 0]
        expected = len(slots) * len(SITES)
        assert covered.sum() <= expected
        out.append(
            dict(
                product=label,
                grid=grid,
                minutes=step,
                members=n,
                fields=" ".join(fields),
                first_stamp_utc=stamp.min(),
                last_stamp_utc=stamp.max(),
                sites=covered.any(axis=0).sum(),
                start_utc=left,
                end_utc_exclusive=right,
                expected_site_times=expected,
                complete_site_times=covered.sum(),
                pct_complete=round(100 * covered.sum() / expected, 4),
            )
        )

    for label, (name, step, n, fields, grid) in obs.items():
        print(f"Checking {label}", flush=True)
        path = INTERIM / (name + ".parquet")
        cols = ["site_code", "datetime", *fields]
        if n > 1:
            cols.append("member")
        t = pq.read_table(path, columns=cols, filters=[("site_code", "in", SITES.tolist())])
        j = pc.index_in(t["site_code"], value_set=pa.array(SITES)).to_numpy()
        stamp, ix = np.unique(
            t["datetime"].cast(pa.timestamp("ns")).to_numpy(), return_inverse=True
        )
        stamp = pd.DatetimeIndex(stamp, tz="UTC")
        assert np.all(np.diff(stamp.asi8) % (step * 60 * 10**9) == 0)
        k = t["member"].to_numpy() if n > 1 else np.zeros(len(j), dtype=np.int8)
        shape = (len(stamp), len(SITES), n)
        loc = np.ravel_multi_index((ix, j, k), shape)
        assert np.bincount(loc).max() == 1
        exists = np.zeros(shape, dtype=bool)
        ok = np.ones(len(j), dtype=bool)
        for key in fields:
            ok &= np.isfinite(t[key].to_numpy())
        exists.ravel()[loc] = ok
        record(label, step, n, grid, fields, stamp, exists.all(axis=-1))
    paths = sorted((INTERIM / "thermal").glob("observed_temp_*.parquet"))
    series = pd.concat([pd.read_parquet(p, columns=SITES.tolist()) for p in paths])
    assert series.index.is_unique and series.columns.equals(SITES)
    record(
        "NOAA GHCNh blend",
        30,
        1,
        "Up to three stations",
        ["temperature_C"],
        series.index,
        np.isfinite(series.to_numpy()),
    )
    pd.DataFrame(out).to_csv(DEST / "weather_verification.csv", index=False)


def extras():
    import eccodes as ec
    import netCDF4 as nc

    # These are surviving GRIB examples only. Do not extrapolate their grid throughout.
    documents = []
    for f in sorted((WEATHER / "tigge_ens/control_forecast").glob("*.grib")) + sorted(
        (WEATHER / "tigge_maps").glob("*.grib")
    ):
        with f.open("rb") as stream:
            seen = set()
            for _ in range(100):
                msg = ec.codes_grib_new_from_file(stream)
                if msg is None:
                    break
                try:
                    key = ec.codes_get(msg, "shortName")
                    if key not in seen:
                        seen.add(key)
                        documents.append(
                            dict(
                                file=f.name,
                                name=key,
                                field=ec.codes_get(msg, "name"),
                                unit=ec.codes_get(msg, "units"),
                                grid=ec.codes_get(msg, "gridType"),
                                N=ec.codes_get(msg, "N"),
                                step_type=ec.codes_get(msg, "stepType"),
                            )
                        )
                finally:
                    ec.codes_release(msg)
    pd.DataFrame(documents).to_csv(DEST / "weather_grib_examples.csv", index=False)
    obs = []
    for f in sorted((WEATHER / "aifs_ens").glob("*.nc")):
        with nc.Dataset(f) as ncfile:
            step = ncfile["step"]
            assert step.units == "hours"
            cycle = ncfile["run_time"]
            instant = nc.num2date(cycle[...], cycle.units, only_use_cftime_datetimes=False)
            fields = " ".join(sorted(set(ncfile.variables) - set(ncfile.dimensions) - {"run_time"}))
            obs.append(
                dict(
                    run=pd.Timestamp(instant, tz="UTC"),
                    max_step_h=step[:].max(),
                    min_step_h=step[:].min(),
                    members=len(ncfile["number"]),
                    fields=fields,
                )
            )
    pd.DataFrame(obs).groupby(
        ["fields", "min_step_h", "max_step_h", "members"], as_index=False
    ).agg(first_run_utc=("run", "min"), last_run_utc=("run", "max"), runs=("run", "size")).to_csv(
        DEST / "weather_aifs.csv", index=False
    )


if __name__ == "__main__":
    pa.set_cpu_count(3)
    pa.set_io_thread_count(3)
    DEST.mkdir(parents=True, exist_ok=True)
    extras()
    observation_audit()
    forecasts()
