"""Public time alignment checks independent of model forecasts."""
# ruff: noqa: PD011 -- PyArrow list scalars expose values

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "code/data"
OVERLAP = {"Belgium": "BE", "Hungary": "HU", "Germany": "DE", "Netherlands": "NL"}


def neso():
    annual = []
    for year in range(2019, 2027):
        f = DATA / "external/neso" / f"historic_demand_{year}.csv"
        annual.append(pd.read_csv(f, usecols=["SETTLEMENT_PERIOD", "ND"]))
    obs = pd.concat(annual, ignore_index=True)
    interim = pd.read_parquet(
        DATA / "interim/national_demand_halfhourly.parquet", columns=["datetime", "nd"]
    )
    np.testing.assert_array_equal(obs.ND, interim.nd)
    expected = pd.date_range("2019-01-01", periods=len(obs), freq="30min", tz="UTC")
    assert expected.equals(pd.DatetimeIndex(interim.datetime).as_unit("ns"))
    local = expected.tz_convert("Europe/London").normalize()
    np.testing.assert_array_equal(obs.SETTLEMENT_PERIOD, obs.groupby(local).cumcount() + 1)
    counts = obs.groupby(local).size()
    assert counts.isin([46, 48, 50]).all()
    counts[counts != 48].rename("periods").to_csv(
        HERE / "neso_clock_changes.csv", index_label="local_midnight"
    )
    print("Reproduced every period number and load in", len(obs), "half hours", flush=True)


def europe():
    # Time labels of the four excluded countries provide a separate clock check.
    import os

    cache = Path(
        os.environ.get(
            "FEV_CACHE",
            Path.home()
            / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc",
        )
    )
    f = cache / "entsoe/1H/train-00000-of-00001.parquet"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "8536abd6617d51219051ffcdfe68d1efe3807e3b7799f56bdb294b2d9b1f0224"
    )
    a = pq.read_table(f, columns=["id", "timestamp", "target"], use_threads=False)
    rows = []
    for country, code in OVERLAP.items():
        i = a["id"].to_pylist().index(code)
        base = pd.Series(
            a["target"][i].values.to_numpy(False),
            index=pd.to_datetime(a["timestamp"][i].values.to_numpy(False)),
        )
        f = (
            DATA
            / "external/esdf/Data/reformed_data_updated/real_Europe_data_reformed"
            / f"{country}.xlsx"
        )
        source = pd.read_excel(f, usecols=["Data_Hour", "Load"])
        values = pd.Series(
            source.Load.to_numpy(), index=pd.to_datetime(source.Data_Hour, format="%Y/%m/%d/%H")
        )
        for period, months in (("winter", [12, 1, 2]), ("summer", [4, 5, 6, 7, 8, 9])):
            x = values[values.index.month.isin(months)].dropna()
            corr = {i: x.corr(base.shift(i)) for i in range(-2, 3)}
            assert max(corr, key=corr.get) == 0
            rows.append(
                dict(
                    country=country,
                    period=period,
                    observations=len(x),
                    **{f"shift_{k}": v for k, v in corr.items()},
                )
            )
    pd.DataFrame(rows).to_csv(HERE / "europe_clock_check.csv", index=False)
    print(
        "The highest correlations with fev ENTSO-E were at zero lag in all",
        len(rows),
        "comparisons",
        flush=True,
    )


if __name__ == "__main__":
    neso()
    europe()
