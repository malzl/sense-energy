"""Publish complete 51-member benchmark arms to the original scoring pipeline."""

import sys

import pandas as pd

from sense_energy.analysis import forecast_anatomy as fa
from sense_energy.config import REPORTS_DIR


def run(family):
    out = REPORTS_DIR / "foundation_comparison"
    prefix = f"{family}_full_members_weather"
    groups = sorted((out / (prefix + "_chunks")).glob("spread_*.parquet"))
    f = pd.read_parquet(out / (prefix + ".parquet"))
    benchmark = pd.read_parquet(fa.POC / f"forecasts_{family}_ifs.parquet")
    keys = ["site_code", "origin", "target"]
    expected = pd.MultiIndex.from_frame(benchmark[keys])
    if len(groups) != benchmark.origin.nunique() or not expected.is_unique:
        raise ValueError("Incomplete member archive")
    for variant, suffix in (("ifs_control", "ifs_ctrl"), ("ifs_mixture", "ifs_members")):
        name = f"{family}_{suffix}"
        frame = f[f.model.eq(variant)].assign(model=name)
        ix = pd.MultiIndex.from_frame(frame[keys])
        if len(ix) != len(expected) or not ix.is_unique or not ix.isin(expected).all():
            raise ValueError(f"Unmatched targets for {variant}")
        frame.to_parquet(fa.POC / f"forecasts_{name}.tmp", index=False)
        (fa.POC / f"forecasts_{name}.tmp").replace(fa.POC / f"forecasts_{name}.parquet")
    data = pd.concat([pd.read_parquet(path) for path in groups], ignore_index=True)
    cols = [str(i) for i in range(51)]
    if data[cols].isna().any().any() or data.duplicated(["site_code", "target"]).any():
        raise ValueError("Missing or duplicated member")
    z = data[["site_code", "target"]].assign(
        mean=data[cols].mean(axis=1), spread=data[cols].std(axis=1)
    )
    _, panel = fa.poc_panel()
    z = z.merge(fa.actual_long(panel), on=["site_code", "target"], validate="one_to_one")
    scale = z.groupby("site_code").y.transform("mean")
    z["spread_pct"] = 100 * z.spread / scale
    z["mae_pct"] = 100 * (z["mean"] - z.y).abs() / scale
    z["decile"] = pd.qcut(z.spread_pct, 10, labels=False, duplicates="drop")
    z.groupby("decile").agg(
        spread_pct=("spread_pct", "mean"),
        mae_pct=("mae_pct", "mean"),
        observations=("mae_pct", "size"),
    ).to_csv(out / f"{family}_member_spread_skill.csv")


if __name__ == "__main__":
    run(sys.argv[1])
