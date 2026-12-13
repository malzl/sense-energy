"""Validate final scorecards and build the foundation-model section and reproducibility manifest."""

import hashlib
import json
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from updated_mobility import OUT, PROJECT_ROOT, ZIP, evaluate


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def compare_visits():
    errors = pd.read_parquet(OUT / "national_ridge_absolute_errors.parquet")[
        ["day", "id", "m_peer_lags"]
    ].rename(columns={"m_peer_lags": "m_base"})
    for family in ["timestral", "t0gamma", "chronos"]:
        frame = pd.concat(
            [
                pd.read_parquet(p, columns=["day", "id", "actual", "m_peer_lags", "m_base"])
                for p in (OUT / "visit_models" / family).glob("*.parquet")
            ],
            ignore_index=True,
        )
        frame["m_" + family] = (frame.m_peer_lags - frame.actual).abs()
        frame["m_" + family + "_own"] = (frame.m_base - frame.actual).abs()
        cols = ["day", "id", "m_" + family, "m_" + family + "_own"] + (
            [] if "actual" in errors else ["actual"]
        )
        errors = errors.merge(frame[cols], on=["day", "id"], validate="1:1")
    assert len(errors) == 144229
    errors["target"] = "visits"
    evaluate([errors], "national_model_comparison", input_errors=True)
    paired = errors[
        ["day", "id", "actual", "target", "m_t0gamma_own", "m_chronos_own", "m_chronos"]
    ].rename(columns={"m_t0gamma_own": "m_base"})
    evaluate([paired], "national_chronos_vs_t0gamma", input_errors=True)


def main():
    audit = json.loads((OUT / "model_coverage.json").read_text())
    scores = pd.read_csv(OUT / "foundation_electricity_scores.csv")
    keys = None
    for name in ("chronos", "timestral", "t0gamma"):
        assert audit[name]["completed_site_files"] == 45
        parts = [pd.read_parquet(p) for p in (OUT / "models" / name).glob("*.parquet")]
        rows = pd.concat(parts, ignore_index=True)
        assert rows.in80.between(0, rows.slots).all()
        assert rows.history_source.eq("raw_available_at_issue").all()
        assert rows.groupby(["site", "day"]).size().eq(7).all()
        assert rows["cut"].le(rows.attainable + 1e-5).all()
        assert (
            np.isfinite(rows[["abs_error", "peak_error", "pinball", "cut", "attainable", "demand"]])
            .all()
            .all()
        )
        these = set(rows[["site", "day", "method"]].itertuples(index=False, name=None))
        if keys is None:
            keys = these
        assert keys == these
    text = [
        "## Foundation models on matched forecast dates",
        "",
        "Each family issued seven day-ahead half-hourly hospital forecasts on the same 12,657 site-days at 44 sites. One of the 45 candidate meter files had no eligible days. There are 607,540 scored half-hours per configuration. Local delivery days retain the 46/48/50 half-hours across clock changes. A complete nonnegative target day, corresponding visit observations and at least 168 valid half-hours of recent meter history were required. The D−1 16:30 London issue used raw meter observations available within the issue window, a calendar and local IFS temperature, dew point and wind, with same-clock persistence when an issued weather value was unavailable. The 00 UTC D−1 IFS ensemble supplied complete target-day temperature and wind on 12,153 of 12,657 site-days, and dew point on 11,334. The daily ridge weather check uses the IFS control instead. Earlier repository probes used realized weather as a sensitivity. The six-week baseline uses 2,016 half-hours. The operational mobility arm adds previous-day counts to the historical context. Separate diagnostics supply the actual target-day visits or actual university visits. A second baseline/oracle comparison uses 336 half-hours. No foundation-model parameters were fitted.",
        "",
        "Half-hour and daily peak errors are site-normalized percentages. Battery capture is the fraction of total technically attainable peak reduction delivered by an import ceiling planned from the forecast. Power is 20% of trailing fortnight mean import, energy is two hours at that power, and round-trip efficiency is 85%. Storage starts full each day. This measures peak reduction and does not establish financial savings. Coverage is the share of observations in the nominal central 80% interval. The grid score uses all nine deciles.",
        "",
        "| Model | Half-hour error, baseline → lagged visits | Difference [95% interval], pp | Peak error, baseline → lagged | Battery capture, baseline → lagged | Baseline coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    f = scores[scores.subset.eq("all")].set_index(["family", "method", "metric"]).sort_index()
    for model, label in (
        ("chronos", "Chronos-2"),
        ("timestral", "Timestral-209M"),
        ("t0gamma", "T0-Gamma"),
    ):
        base, lagged = f.loc[(model, "base_2016")], f.loc[(model, "prev_day_2016")]

        def pair(k, base=base, lagged=lagged):
            return f"{base.loc[k].value:.3f}% → {lagged.loc[k].value:.3f}%"

        d = lagged.loc["half_hour_nmae"]
        text.append(
            f"| {label} | {pair('half_hour_nmae')} | {d.delta:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}] | {pair('peak_nmae')} | {pair('capture_pct')} | {base.loc['coverage80_pct'].value:.1f}% |"
        )
    text.extend(
        [
            "",
            "Six weeks of meter history versus one week, holding the calendar and issued weather inputs fixed.",
            "",
            "| Model | Half-hour error change (pp) | Peak error change (pp) | Battery capture change (pp) |",
            "|---|---:|---:|---:|",
        ]
    )
    for model, label in (
        ("chronos", "Chronos-2"),
        ("timestral", "Timestral-209M"),
        ("t0gamma", "T0-Gamma"),
    ):
        h = f.loc[(model, "six_weeks_minus_one_week")]

        def change(k, h=h):
            row = h.loc[k]
            return f"{row.delta:+.2f} [{row.lo:+.2f}, {row.hi:+.2f}]"

        text.append(
            f"| {label} | {change('half_hour_nmae')} | {change('peak_nmae')} | {change('capture_pct')} |"
        )
    text.extend(
        [
            "",
            "Daily NHS visit forecasts used May–December, an 84-day input history ending D−2 for the frozen models and the same test labels as ridge. All four methods below share exactly 614 sites, 144,229 site-days and 245 dates. The same-day peer result uses contemporaneous observations.",
            "",
            "| Method | Own history + calendar | Add lagged peers | Difference [95% interval], pp | Same-day peers |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    visitkeys = None
    for model, label in (
        ("", "Ridge"),
        ("_chronos", "Chronos-2"),
        ("_timestral", "Timestral-209M"),
        ("_t0gamma", "T0-Gamma"),
    ):
        data = pd.read_csv(OUT / f"national_visits{model}_scores.csv").set_index("method")
        assert (
            data.sites.eq(614).all() and data.site_days.eq(144229).all() and data.days.eq(245).all()
        )
        assert (OUT / f"national_visits{model}_cohort.json").read_bytes() == (
            OUT / "national_visits_cohort.json"
        ).read_bytes()
        if model:
            paths = list((OUT / "visit_models" / model[1:]).glob("*.parquet"))
            assert len(paths) == 40
            items = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
            assert not items.duplicated(["id", "day"]).any()
            current = set(items[["id", "day"]].itertuples(index=False, name=None))
            if visitkeys is not None:
                assert current == visitkeys
            visitkeys = current
        b, p, o = (data.loc["m_" + k] for k in ["base", "peer_lags", "peer_today"])
        text.append(
            f"| {label} | {b.nmae:.3f}% | {p.nmae:.3f}% | {p.delta_pp:+.3f} [{p.lo:+.3f}, {p.hi:+.3f}] | {o.nmae:.3f}% |"
        )
    text.extend(
        [
            "",
            "The complete scorecard also includes peak timing in hours, pinball in kW, normalized quantile-grid CRPS, central 80% coverage, short-context controls and separate heatwave, cold-spell, holiday, strike, unusual-footfall and typical days. Extreme-event subgroup sizes are limited.",
            "",
            "| Original three-hospital origin-weather replay | Daily error, local → origin-weighted | Peak error, local → origin-weighted | Battery capture, local → origin-weighted |",
            "|---|---:|---:|---:|",
        ]
    )
    compare_visits()
    legacy = OUT / "legacy_fm/foundation_comparison"
    for name in ("timestral", "t0gamma"):
        origins = json.loads((legacy / f"{name}_visitor_origins.json").read_text())
        overlap = json.loads((legacy / f"{name}_overlap_footfall.json").read_text())
        assert overlap["test_dates"] == 245
        daily = origins["daily"]["equal_site_nmae_pct"]
        peaksection = next(v for v in origins.values() if isinstance(v, dict) and "metrics" in v)
        metrics = peaksection["metrics"]

        def fmt(row):
            return f"{row['site_weather']:.2f}% → {row['mobility']:.2f}%"

        text.append(
            f"| {name} | {fmt(daily)} | {fmt(metrics['peak_size_nmae_pct'])} | {fmt(metrics['battery_cut_captured_pct'])} |"
        )
    text.extend(
        [
            "",
            "[Chronos versus T0-Gamma](national_chronos_vs_t0gamma_scores.csv) · [Matched model-versus-ridge contrasts](national_model_comparison_scores.csv) · [Model comparison figure](model_comparison.pdf) · [Half-hourly scorecard](foundation_electricity_scores.csv) · [Model coverage](model_coverage.json) · [Leave-one-month-out and monthly ridge results](national_visits_monthly.csv) · [One-degree heat threshold sensitivity](event_heat_minus_one_degree.csv) · [Source and cluster checks](source_and_cluster_checks.json)",
        ]
    )
    report = OUT / "readout.md"
    s = report.read_text()
    prefix = s.split("## Foundation models on matched forecast dates")[0].split(
        "## Local artifacts"
    )[0]
    suffix = "## Local artifacts" + s.split("## Local artifacts", 1)[1]
    report.write_text(prefix.rstrip() + "\n\n" + "\n".join(text) + "\n\n" + suffix)
    from updated_mobility_figures import model_comparison

    model_comparison()
    scripts = sorted(Path(__file__).parent.glob("updated_mobility*.py"))
    artifacts = [
        p
        for p in OUT.iterdir()
        if p.suffix in (".csv", ".json", ".pdf", ".md", ".png")
        and p.name not in ("manifest.json", "run_log.md")
    ]
    info = dict(
        archive_sha256=digest(ZIP),
        license_attribution=json.loads((OUT / "inventory.json").read_text())["attribution"],
        local_result_sha256={
            str(p.relative_to(OUT)): digest(p)
            for p in sorted(OUT.rglob("*"))
            if p.suffix == ".parquet" or (p.suffix == ".json" and "legacy_fm" in p.parts)
        },
        repo_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
        script_sha256={p.name: digest(p) for p in scripts},
        aggregate_sha256={p.name: digest(p) for p in sorted(artifacts)},
        versions={
            k: metadata.version(k)
            for k in (
                "pandas",
                "numpy",
                "torch",
                "scikit-learn",
                "scipy",
                "geopandas",
                "chronos-forecasting",
            )
        },
        quantiles=[i / 10 for i in range(1, 10)],
        checkpoints={
            "chronos": "29ec3766d36d6f73f0696f85560a422f50e8498c",
            "timestral": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
            "t0gamma": "fef67abad3eed4f227c7b536a6e8ee4e9ab1080d",
        },
    )
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
