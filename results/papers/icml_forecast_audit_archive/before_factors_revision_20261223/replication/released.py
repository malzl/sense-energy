"""Reproduce the two descriptive comparisons using aggregate scores only."""

import argparse
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parent / "tables"
MODELS = ("timesfm-2.5", "timesfm-3")


def family(task):
    name = re.sub(r"_\d+[THDWMQY]$", "", task.split("/")[0])
    for key in ("favorita", "fred", "boomlet", "epf", "proenfo", "solar", "rohlik", "uk_covid"):
        if name.startswith(key + "_"):
            return key
    return name


def from_fev(archive):
    """Read three unmodified submissions from the Git archive in README_released.md."""
    prefix = "benchmarks/fev_bench/results/"
    with tarfile.open(archive, "r:*") as tar:
        a, b, c = [
            pd.read_csv(tar.extractfile(prefix + file + ".csv"))
            .set_index("task_name", verify_integrity=True).sort_index()
            for file in ("timesfm-2_5", "timesfm-3", "chronos-2")
        ]
    spec = ["dataset_config", "target", "seasonality", "initial_cutoff", "quantile_levels",
            "num_forecasts", "horizon", "num_windows", "window_step_size"]
    for ref in (b, c):
        pd.testing.assert_frame_equal(a[spec], ref[spec])
        assert not ref.trained_on_this_dataset.any()
    return pd.DataFrame(dict(
        family=a.index.map(family), flag=a.trained_on_this_dataset,
        sql25=a.SQL, sql3=b.SQL, sql_chronos2=c.SQL,
        same3=a.dataset_fingerprint == b.dataset_fingerprint,
        same_chronos2=a.dataset_fingerprint == c.dataset_fingerprint,
    )).reset_index()


def benchmark(df):
    assert len(df) == df.task_name.nunique() == 100
    assert (df[["sql25", "sql3", "sql_chronos2"]] > 0).all().all()
    assert df.flag.sum() == 10 and not df.same3.any() and df.same_chronos2.all()
    families, ix = np.unique(df.family, return_inverse=True)
    assert len(families) == 34
    weight = np.random.default_rng(9991).exponential(size=(4999, len(families)))[:, ix]
    keep = ~df.family.isin(["kdd_cup_2022", "proenfo"])
    print("fev-bench, TimesFM 2.5 SQL reduction (%) relative to each comparator")
    for ref in ("sql3", "sql_chronos2"):
        ratios = np.log(df.sql25 / df[ref])
        for name, mask in (("flagged", df.flag), ("other", ~df.flag),
                           ("flagged without KDD and ProEnFo", df.flag & keep)):
            z = ratios[mask].to_numpy()
            w = weight[:, mask]
            gains = 100 * (1 - np.exp((w @ z) / w.sum(axis=1)))
            lo, hi = np.percentile(gains, [2.5, 97.5])
            print(f"{ref} {name}  {100 * (1 - np.exp(z.mean())):.4f} [{lo:.2f}, {hi:.2f}]"
                  f"  wins {(z < 0).sum()}/{len(z)}")


def aggregate(losses):
    """Sum across turbines per origin and count improvements across turbines."""
    assert not losses.duplicated(["model", "input", "site", "window"]).any()
    keys = ["model", "input"]
    assert losses.groupby(keys).size().eq(1340).all() and len(losses) == 6 * 1340
    count = losses.pivot(index=["window", "site"], columns=keys, values="count")
    assert count.shape == (1340, 6) and count.nunique(axis=1).eq(1).all()
    origin = losses.groupby(keys + ["window"])[["count", "crps_sum", "mae_sum"]].sum()
    site = losses.groupby(keys + ["site"])[["crps_sum", "mae_sum"]].sum()
    wins = (site.xs("repeat", level="input") < site.xs("native", level="input"))
    totals = wins.groupby(level="model").sum().rename(columns={"crps_sum": "crps", "mae_sum": "mae"})
    return origin.reset_index(), totals.reset_index()


def wind(df, wins):
    weights = np.random.default_rng(10863).exponential(size=(9999, 5)).repeat(2, axis=1)
    assert len(df) == 60 and df.window.nunique() == 10
    assert df.groupby("window")["count"].nunique().eq(1).all()
    assert df.groupby(["model", "input"])["count"].sum().eq(127933).all()
    print("KDD mean scores and percentage reduction on repeating half hours")
    for model in MODELS:
        for metric in ("crps", "mae"):
            a = df[df.model == model].pivot(index="window", columns="input", values=metric + "_sum")
            scores = a.sum() / 127933
            gains = 100 * (1 - (weights @ a["repeat"]) / (weights @ a.native))
            lo, hi = np.percentile(gains, [2.5, 97.5])
            print(f"{model} {metric}  native {scores.native:.2f}  repeated {scores['repeat']:.2f}"
                  f"  original 10 min {scores.original:.2f}"
                  f"  reduction {100 * (1 - scores['repeat']/scores.native):.2f} [{lo:.2f}, {hi:.2f}]"
                  f"  wins {(a['repeat'] < a.native).sum()}/10 origins"
                  f" and {wins.set_index('model').loc[model,metric]}/134 turbines")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fev", type=Path, help="Check the packaged table against a local Git archive")
    args = parser.parse_args()
    bench = pd.read_csv(TABLES / "released_benchmark.csv")
    if args.fev:
        pd.testing.assert_frame_equal(bench, from_fev(args.fev), rtol=1e-12, atol=1e-12)
    benchmark(bench)
    wind(pd.read_csv(TABLES / "released_wind.csv"), pd.read_csv(TABLES / "released_wins.csv"))
