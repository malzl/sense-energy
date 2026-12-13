"""Matched daily forecast tests and hierarchical scoring of issued thermal covariates."""

import numpy as np
import pandas as pd
from mobility_demand_learners import ARMS, model
from mobility_demand_panel import DEST
from mobility_demand_scores import group_list, national_weights
from threadpoolctl import threadpool_limits

from sense_energy.config import INTERIM_DIR, REPORTS_DIR
from sense_energy.features.thermal import BASES, LOCAL, free_running, join_daily

OUT = REPORTS_DIR / "thermal_weather"
DEGREES = ["issued_" + k for k in BASES]
ENS = ["issued_ens_" + k for k in BASES]
ARMS_THERMAL = {
    "estate": ARMS["estate"],
    "mean_hinges": ARMS["estate"] + ["mean_hdd15_5", "mean_cdd22"],
    "path_degrees": ARMS["estate"] + DEGREES,
    "ensemble_degrees": ARMS["estate"] + DEGREES + ENS,
    "building_proxy": ARMS["estate"] + DEGREES + ["issued_free_running_c"],
    "fixed_geometry": ARMS["estate"] + DEGREES + ["fixed_height_c"],
    "matched_geometry": ARMS["estate"] + DEGREES + ["reported_height_c"],
}
COMPARISONS = [
    ("estate", "chronos"),
    ("mean_hinges", "estate"),
    ("path_degrees", "estate"),
    ("path_degrees", "mean_hinges"),
    ("ensemble_degrees", "path_degrees"),
    ("building_proxy", "path_degrees"),
    ("matched_geometry", "fixed_geometry"),
]


def augment(path, reference):
    df = join_daily(pd.read_parquet(path).dropna(subset=["actual", "chronos"]), "issued")
    df = df.join(reference, on=["day", "site"], validate="many_to_one")
    good = df.fixed_height_c.notna() & df.issued_free_running_c.notna()
    df["reported_height_c"] = df.issued_free_running_c.where(good)
    df["fixed_height_c"] = df.fixed_height_c.where(good)
    df["mean_hdd15_5"] = (15.5 - df.temperature).clip(lower=0)
    df["mean_cdd22"] = (df.temperature - 22).clip(lower=0)
    return df


def fits(train, test):
    y = np.log(train.actual / train.chronos)
    out = test[["day", "site", "chronos", "actual", "issued_free_running_c"]].copy()
    for k, cols in ARMS_THERMAL.items():
        out[k] = test.chronos * np.exp(model().fit(train[cols], y).predict(test[cols]))
    return out


def scores(frame, meta, year):
    dates = pd.date_range(frame.day.min(), frame.day.max())
    rng = np.random.default_rng(20261128)
    blocks = rng.integers(len(dates), size=(1000, int(np.ceil(len(dates) / 14))))
    draws = ((blocks[:, :, None] + np.arange(14)) % len(dates)).reshape(1000, -1)[:, : len(dates)]
    weights = np.vstack(
        [np.ones(len(dates)), [np.bincount(i, minlength=len(dates)) for i in draws]]
    )

    def wide(col):
        return frame.pivot(index="day", columns="site", values=col).reindex(index=dates)

    actual = wide("actual")
    denom = weights @ actual.fillna(0).to_numpy()
    eligible = actual.columns
    den = np.where(denom > 0, denom, np.nan)
    nmae = {
        k: 100 * (weights @ (wide(k) - actual).abs().fillna(0).to_numpy()) / den
        for k in ["chronos", *ARMS_THERMAL]
    }
    national, share = national_weights(meta.loc[eligible])
    groups = (
        list(group_list(meta))
        + [("site", s, [s]) for s in eligible]
        + [("case_mix", "England type-weighted hospital", national[national > 0].index)]
    )
    rows = []
    for level, name, sites in groups:
        sites = eligible.intersection(sites)
        if not len(sites):
            continue
        ix = eligible.get_indexer(sites)
        wt = national.loc[sites] if level == "case_mix" else np.ones(len(ix))
        for arm, ref in COMPARISONS:
            a = np.average(nmae[arm][:, ix], axis=1, weights=wt)
            b = np.average(nmae[ref][:, ix], axis=1, weights=wt)
            diff = a - b
            lo, hi = (
                np.nanquantile(diff[1:], [0.025, 0.975])
                if np.isfinite(diff[1:]).sum() >= 950
                else (np.nan, np.nan)
            )
            rows.append(
                dict(
                    year=year,
                    level=level,
                    group=name,
                    sites=len(ix),
                    site_days=int(actual[sites].count().sum()),
                    model=arm,
                    reference=ref,
                    nmae=a[0],
                    reference_nmae=b[0],
                    delta_pp=diff[0],
                    lo=lo,
                    hi=hi,
                    england_type_coverage=share if level == "case_mix" else np.nan,
                )
            )
    return pd.DataFrame(rows)


def main():
    temp = pd.concat(
        [
            pd.read_parquet(p)
            for p in sorted((INTERIM_DIR / "thermal").glob("issued_temp_*.parquet"))
        ]
    )
    temp = temp.loc["2023-12-15":"2025-12-31"]
    fixed = pd.DataFrame(
        free_running(temp.to_numpy(), np.full(len(temp.columns), 3.0)),
        index=temp.index,
        columns=temp.columns,
    )
    day = fixed.index.tz_convert(LOCAL).tz_localize(None).normalize().rename("day")
    daily = fixed.groupby(day)
    mean = daily.mean().where(daily.count().eq(daily.size(), axis=0))
    reference = mean.rename_axis(columns="site").stack(future_stack=True).rename("fixed_height_c")
    hist = augment(DEST / "panel.parquet", reference)
    future = augment(DEST / "replication_2025.parquet", reference)
    meta = pd.read_csv(DEST / "roster.csv").set_index("site")
    hist = hist.dropna(subset=["temperature", *DEGREES, *ENS])
    future = future.dropna(subset=["temperature", *DEGREES, *ENS])
    chunks = []
    with threadpool_limits(limits=2):
        for start in pd.date_range("2024-07-01", "2024-12-01", freq="MS"):
            chunks.append(
                fits(
                    hist[hist.day <= start - pd.Timedelta(days=2)],
                    hist[hist.day.between(start, start + pd.offsets.MonthEnd())],
                )
            )
        y25 = fits(hist[hist.day <= "2024-12-30"], future)
    y24 = pd.concat(chunks)
    OUT.mkdir(exist_ok=True)
    both = pd.concat([y24, y25])
    both.to_parquet(OUT / "daily_forecasts.parquet", index=False)
    result = pd.concat([scores(y24, meta, 2024), scores(y25, meta, 2025)])
    result.to_csv(OUT / "daily_scores.csv", index=False)
    print(
        result.query("group=='Inpatient hospitals'")[
            ["year", "model", "reference", "sites", "site_days", "delta_pp", "lo", "hi"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
