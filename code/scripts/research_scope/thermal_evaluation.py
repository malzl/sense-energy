"""Score matched foundation forecasts and verify issued exposures against station observations."""

import argparse

import numpy as np
import pandas as pd

from sense_energy.analysis.trust_transfer import score_transfer
from sense_energy.config import INTERIM_DIR, REPORTS_DIR, load_config
from sense_energy.experiments import poc
from sense_energy.features.thermal import BASES, LOCAL

OUT = REPORTS_DIR / "thermal_weather"
THERMAL = INTERIM_DIR / "thermal"


def benchmark(families):
    cfg = load_config("code/configs/experiments/poc.yaml")
    panel = poc.load_panel(cfg)
    point = {}
    scores = []
    for family in families:
        raw = pd.read_parquet(REPORTS_DIR / "poc" / f"forecasts_{family}_ifs.parquet")
        aug = pd.read_parquet(OUT / f"{family}.parquet")
        key = ["target", "site_code", "origin"]
        if not raw.set_index(key).sort_index().index.equals(aug.set_index(key).sort_index().index):
            raise ValueError(f"Mismatched targets for {family}")
        for label, frame in [("base", raw), ("degrees", aug)]:
            name = family + "_" + label
            f = frame.assign(model=name)
            per, pooled, _ = poc.score(f, panel, cfg["quantiles"])
            scores.append(per)
            point[name] = 2 * f.pivot(index="target", columns="site_code", values="point")
    actual = 2 * panel.y_raw.loc[point[name].index, panel.sites]
    train = panel.y_raw.loc[: cfg["train_end"], panel.sites]
    hardware = 0.2 * (2 * train.mean())
    out = score_transfer(
        actual, point, panel.site_meta.trust_id, {}, hardware, split="existing-site benchmark"
    )
    pd.concat(scores).to_csv(OUT / "foundation_site_scores.csv", index=False)
    out["summary"].to_csv(OUT / "foundation_metrics.csv", index=False)
    contrasts = out["paired"]
    parts = []
    for family in families:
        pair = contrasts[
            (contrasts.method == family + "_base") & (contrasts.reference == family + "_degrees")
        ].copy()
        pair["family"] = family
        pair[["difference", "lo", "hi"]] = -pair[["difference", "hi", "lo"]].to_numpy()
        parts.append(pair.drop(columns=["method", "reference"]))
    pd.concat(parts).to_csv(OUT / "foundation_degree_minus_base.csv", index=False)


def weather_check():
    issued = pd.read_parquet(THERMAL / "issued_daily.parquet")
    observed = pd.read_parquet(THERMAL / "observed_daily.parquet")
    paths = sorted(THERMAL.glob("issued_temp_*.parquet"))
    means = []
    for path in paths:
        x = pd.read_parquet(path)
        local = x.index.tz_convert(LOCAL).tz_localize(None).normalize().rename("date")
        means.append(x.groupby(local).mean())
    mean = pd.concat(means)
    mean.columns.name = "site_code"
    data = issued.join(observed).join(mean.stack(future_stack=True).rename("issued_mean"))
    inpatient = (
        pd.read_csv(REPORTS_DIR / "updated_mobility/demand_hierarchy/roster.csv")
        .dropna(subset="hospital_type")
        .site
    )
    data = data.loc[(slice("2024-07-01", "2025-12-31"), inpatient), :].reset_index()
    duration = (
        (data.date + pd.DateOffset(days=1)).dt.tz_localize(LOCAL) - data.date.dt.tz_localize(LOCAL)
    ).dt.total_seconds() / 86400
    rows = []
    for term, (base, sign) in BASES.items():
        y = data["obs_" + term]
        preds = {
            "daily_mean": np.maximum(sign * (data.issued_mean - base), 0) * duration,
            "control_path": data["issued_" + term],
            "member_paths": data["issued_ens_" + term],
        }
        ok = y.notna() & np.isfinite(np.column_stack(list(preds.values()))).all(axis=1)
        for year, data_year in data.groupby(data.date.dt.year):
            mask = ok & data.index.isin(data_year.index)
            for name, p in preds.items():
                error = p[mask] - y[mask]
                by_site = error.abs().groupby(data.site_code[mask]).mean()
                rows.append(
                    dict(
                        year=year,
                        exposure=term,
                        method=name,
                        sites=len(by_site),
                        site_days=len(error),
                        mean_site_mae=by_site.mean(),
                        mean_site_bias=error.groupby(data.site_code[mask]).mean().mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "exposure_validation.csv", index=False)


def long_panel():
    from sense_energy.analysis import weather_causal as wc
    from sense_energy.features.thermal import join_daily

    base = wc.panel()
    base = join_daily(base, "observed", day="date", site="site_code")
    grid = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet",
        columns=["date", "site_code", "hdd_15_5", "cdd_18", "n_hours"],
    )
    grid = grid.rename(
        columns={"hdd_15_5": "grid_hdd", "cdd_18": "grid_cdd", "n_hours": "grid_hours"}
    )
    base = base.merge(grid, on=["date", "site_code"], validate="one_to_one")
    duration = (
        (base.date + pd.DateOffset(days=1)).dt.tz_localize(LOCAL) - base.date.dt.tz_localize(LOCAL)
    ).dt.total_seconds() / 86400
    for term in ["grid_cdd", "grid_hdd"]:
        base[term] = (base[term] * duration).where(base.grid_hours.eq(duration * 24))
    base["mean_hdd"] = (15.5 - base.obs_temp_c).clip(lower=0) * duration
    base["mean_cdd"] = (base.obs_temp_c - 18).clip(lower=0) * duration
    terms = {
        "station_path": ["obs_hdd15_5", "obs_cdd18"],
        "station_daily_mean": ["mean_hdd", "mean_cdd"],
        "era5_hourly": ["grid_hdd", "grid_cdd"],
    }
    base = base.dropna(subset=[c for pair in terms.values() for c in pair])
    rows = []
    for group, members in wc.GROUPS.items():
        g = base[base.group.isin(members)]
        for metric, pair in terms.items():
            for spec, params in wc.SPECS.items():
                fit = wc._fit(g, "log_kw", pair + params["controls"], params["fe"])
                rows.append(
                    wc._pct(wc._tidy(fit, pair)).assign(
                        group=group,
                        spec=spec,
                        source=metric,
                        sites=g.site_code.nunique(),
                        fitted_rows=fit._N,
                    )
                )
    pd.concat(rows).to_csv(OUT / "multiyear_fixed_effects.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["weather", "forecast", "panel"])
    parser.add_argument("--models", nargs="+", default=["chronos2", "t0gamma", "timestral"])
    args = parser.parse_args()
    if args.stage == "weather":
        weather_check()
    elif args.stage == "panel":
        long_panel()
    else:
        benchmark(args.models)
