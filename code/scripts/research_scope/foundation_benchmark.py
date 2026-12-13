"""Score each model against observed electricity on the original benchmark origins."""

import argparse

import numpy as np
import pandas as pd

from sense_energy.analysis import forecast_record
from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import poc
from sense_energy.experiments.forecast_probe import setup


def run(level="site"):
    cfg, panel = setup()
    if level != "site":
        cfg["level"] = level
        panel = poc.load_panel(cfg)
    folder = poc.outputs_dir(cfg)
    out = REPORTS_DIR / "foundation_comparison"
    out.mkdir(parents=True, exist_ok=True)
    reports = [[], [], []]
    points = []
    keys = ["site_code", "origin", "target"]
    baseline = pd.read_parquet(folder / "forecasts_baselines.parquet")
    naive = baseline.loc[baseline.model.eq("seasonal_naive")].set_index(keys)
    for model in ("chronos2", "t0beta", "timestral", "t0gamma"):
        for suffix in ("", "_ifs", "_era5"):
            path = folder / f"forecasts_{model}{suffix}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path).set_index(keys)
            if (
                not frame.index.is_unique
                or len(frame) != len(naive)
                or not frame.index.isin(naive.index).all()
            ):
                raise ValueError(f"Forecast keys differ for {path}")
            results = poc.score(pd.concat([naive, frame]).reset_index(), panel, cfg["quantiles"])
            if level == "site":
                per_site = (
                    results[0].loc[results[0].model.eq(model + suffix)].set_index("site_code")
                )
                points.append(
                    dict(
                        model=model + suffix,
                        point_definition="archived",
                        nmae_pct=100 * per_site.nmae.mean(),
                    )
                )
                targets = frame.index.get_level_values("target")
                sites = frame.index.get_level_values("site_code")
                ti = panel.y_raw.index.get_indexer(targets)
                si = panel.y_raw.columns.get_indexer(sites)
                if min(ti) < 0 or min(si) < 0:
                    raise ValueError("Median sensitivity keys outside the meter panel")
                actual = panel.y_raw.to_numpy()[ti, si]
                y = pd.DataFrame(
                    {"site": sites, "actual": actual, "error": abs(frame.q50.to_numpy() - actual)}
                ).dropna()
                by = y.groupby("site")[["actual", "error"]].sum()
                points.append(
                    dict(
                        model=model + suffix,
                        point_definition="median",
                        nmae_pct=100 * (by.error / by.actual).mean(),
                    )
                )
            for table, result in zip(reports, results, strict=True):
                table.append(result[result.model.ne("seasonal_naive")])
    if level == "site":
        pd.DataFrame(points).to_csv(out / "benchmark_point_definitions.csv", index=False)
        site_scores = pd.concat(reports[0])
        differences = []
        for metric, scale in (("nmae", 100), ("crps_q", 1), ("coverage_80", 100)):
            matrix = site_scores.pivot(index="site_code", columns="model", values=metric)
            for suffix in ("", "_ifs", "_era5"):
                reference = "chronos2" + suffix
                if reference not in matrix:
                    continue
                for m in ("timestral", "t0gamma"):
                    name = m + suffix
                    if name not in matrix:
                        continue
                    delta = scale * (matrix[name] - matrix[reference])
                    grouped = delta.groupby(panel.site_meta.trust_id).agg(["sum", "count"])
                    if grouped["count"].sum() != len(delta):
                        raise ValueError("Incomplete paired trust membership")
                    a = grouped.to_numpy()
                    rng = np.random.default_rng(20261126)
                    draws = a[rng.integers(len(a), size=(2000, len(a)))].sum(axis=1)
                    lo, hi = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
                    differences.append(
                        dict(
                            model=name,
                            reference=reference,
                            metric=metric,
                            trusts=len(a),
                            sites=len(delta),
                            difference=delta.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        pd.DataFrame(differences).to_csv(out / "benchmark_site_paired.csv", index=False)
    if level == "site":
        historical_pairs = [
            (new, reference, f"{new} vs {reference}")
            for family in ("timestral", "t0gamma")
            for new, reference in [
                (family, "chronos2"),
                (family + "_ifs", "chronos2_ifs"),
                (family + "_era5", "chronos2_era5"),
                (family + "_ifs", family),
                (family + "_ifs", "lightgbm_ifs"),
                (family + "_ifs", "lightgbm_ifs_heat"),
                (family + "_ifs", "lightgbm_ifs_eric"),
                (family + "_ifs", "lightgbm_ifs_noid"),
                (family + "_ifs_ctrl", family + "_ifs"),
                (family + "_ifs_members", family + "_ifs"),
            ]
            if (folder / f"forecasts_{new}.parquet").is_file()
            and (folder / f"forecasts_{reference}.parquet").is_file()
        ]
        forecast_record.model_differences(panel, historical_pairs).to_csv(
            out / "benchmark_site_week_paired.csv", index=False
        )
    for name, parts in zip(("site", "pooled", "lead"), reports, strict=True):
        pd.concat(parts, ignore_index=True).to_csv(
            out / f"benchmark_{level}_{name}.csv", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level", default="site")
    run(p.parse_args().level)
