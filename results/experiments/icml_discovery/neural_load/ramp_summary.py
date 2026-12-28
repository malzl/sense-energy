"""Paired score differences for the five weekly load panels, reported per prior."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASKS = ("proenfo_gfc12", "proenfo_gfc14", "proenfo_gfc17", "ercot_1H", "entsoe_1H")
METRICS = (
    "history",
    "static_composite",
    "adaptive_composite",
    "static_ramp",
    "adaptive_ramp",
    "joint_control",
    "any_control",
    "rank_net",
)
BASELINES = (
    "history",
    "joint_control",
    "any_control",
    "rank_net",
    "rank_cal",
    "affine_net",
    "scalar",
    "smooth_expert",
    "expert",
    "analogue",
    "gaussian",
    "static_composite",
    "static_ramp",
    "adaptive_ramp",
    "static_energy_variogram",
    "energy_variogram_fit",
)
TARGETS = ("adaptive_composite", "static_composite", "static_ramp", "adaptive_ramp")


def summary():
    all_rows = []
    all_metrics = []
    details = []
    for prior in ("local", "chronos"):
        source = pd.read_csv(HERE / (prior + "_ramp.csv"))
        val = pd.read_csv(HERE / (prior + "_validation.csv"))
        prev = pd.read_csv(HERE / (prior + "_weekly.csv")).query(
            'family=="smooth_only" and metric=="ramp"'
        )
        assert set(val.task) == set(source.task) == set(TASKS)
        assert not source.duplicated(["task", "method", "ref"]).any()
        assert np.isfinite(
            source[["mean", "ref_mean", "diff", "low", "high", "skill"]].to_numpy()
        ).all()
        assert (source["mean"] > 0).all() and (source["ref_mean"] > 0).all()
        assert val.gap_days.min() >= 0
        for task in TASKS:
            z = source[source.task.eq(task)]
            assert set(METRICS).issubset(set(z.ref))
            assert z.N.eq(z.N.iloc[0]).all()
            base = z[z.ref.eq("history")].set_index("method")
            chosen = val[val.task == task].set_index("method")
            best = {}
            for name in (
                "expert",
                "smooth_expert",
                "gaussian",
                "analogue",
                "joint_control",
                "any_control",
                "scalar",
            ):
                hit = chosen[chosen["selected_" + name]]
                assert len(hit) == 1
                best[name] = hit.index[0]
                key = "gaussian_single" if best[name] == "gaussian" else best[name]
                np.testing.assert_allclose(
                    base.loc[name, "mean"], base.loc[key, "mean"], rtol=0.0, atol=1.0e-10
                )
            other = prev[prev.task == task]
            for method in TARGETS:
                for ref in BASELINES:
                    if method == ref:
                        continue
                    if ref in ("static_energy_variogram", "energy_variogram_fit"):
                        if method.endswith("_ramp"):
                            continue
                        entry = other[
                            (other.method == method.removesuffix("_composite")) & (other.ref == ref)
                        ]
                        sign = 1.0
                    else:
                        entry = z[(z.method == ref) & (z.ref == method)]
                        sign = -1.0
                    assert len(entry) == 1
                    r = entry.iloc[0]
                    vals = dict(
                        task=task,
                        prior=prior,
                        method=method,
                        ref=ref,
                        selected=best.get(ref, ref),
                        n=r.N,
                        series=r.series,
                        blocks=r.blocks,
                        mean=r["mean"] if sign > 0 else r.ref_mean,
                        ref_mean=r.ref_mean if sign > 0 else r["mean"],
                        diff=sign * r["diff"],
                        low=r.low if sign > 0 else -r.high,
                        high=r.high if sign > 0 else -r.low,
                        better_series=r.negative if sign > 0 else r.positive,
                    )
                    vals["ratio"] = vals["mean"] / vals["ref_mean"]
                    vals["skill"] = 100 * (1 - vals["ratio"])
                    np.testing.assert_allclose(
                        vals["diff"], vals["mean"] - vals["ref_mean"], atol=1.0e-10, rtol=0.0
                    )
                    all_rows.append(vals)
            details.append(
                dict(
                    prior=prior,
                    task=task,
                    series=base.iloc[0].series,
                    windows=int(base.iloc[0].N / base.iloc[0].series),
                    fit_rows=chosen.fit.iloc[0],
                    validation_rows=chosen.validation.iloc[0],
                    **{
                        name: base.loc[name, "mean"]
                        for name in (
                            "history",
                            "adaptive_composite",
                            "static_composite",
                            "static_ramp",
                            "adaptive_ramp",
                            "joint_control",
                            "any_control",
                            "rank_net",
                            "rank_cal",
                            "affine_net",
                            "gaussian",
                            "analogue",
                            "expert",
                        )
                    },
                    selected_joint=best["joint_control"],
                    selected_any=best["any_control"],
                )
            )
    df = pd.DataFrame(all_rows)
    df.to_csv(HERE / "ramp_paired.csv", index=False)
    for (prior, method, ref), g in df.groupby(["prior", "method", "ref"]):
        assert len(g) == 5 and g.series.sum() == 34 and g.n.sum() == 570
        values = g.set_index("task").ratio.reindex(TASKS).to_numpy()
        logs = np.log(values)
        loo = 100 * (1.0 - np.exp((logs.sum() - logs) / 4))
        all_metrics.append(
            dict(
                prior=prior,
                method=method,
                ref=ref,
                median_skill=100 * (1.0 - np.median(values)),
                geometric_skill=100 * (1.0 - np.exp(logs.mean())),
                min_leave_one_out=loo.min(),
                max_leave_one_out=loo.max(),
                tasks_won=(values < 1.0).sum(),
                tasks_clear=(g.high < 0.0).sum(),
                tasks_lost=(g.low > 0.0).sum(),
                series_won=g.better_series.sum(),
                **dict(zip(TASKS, 100 * (1 - values), strict=True)),
            )
        )
    tab = pd.DataFrame(all_metrics)
    tab.to_csv(HERE / "ramp_robust.csv", index=False)
    pd.DataFrame(details).to_csv(HERE / "ramp_scores.csv", index=False)
    names = dict(zip(TASKS, ("GEFCom12", "GEFCom14", "GEFCom17", "ERCOT", "ENTSO-E"), strict=True))
    lines = [
        "# Weekly ramp forecasts",
        "",
        "The table gives the percentage reduction in CRPS for the largest absolute hourly change. Positive values favour the named pool. An asterisk marks a paired 95% interval for the score difference that excludes zero. There are five or ten time blocks per task. The intervals condition on the fits and do not adjust for multiple comparisons.",
        "",
        "The joint control minimises validation CRPS among the individual proposals, analogue shuffles and Gaussian copulas. The unrestricted control also allows direct scalar calibration. All pools below use five proposals and the three-target CRPS objective.",
        "",
    ]
    for prior in ("local", "chronos"):
        lines.extend(
            [
                "## " + ("Locally fitted quantiles" if prior == "local" else "Chronos-2 quantiles"),
                "",
                "| Pool | Comparator | GEFCom12 | GEFCom14 | GEFCom17 | ERCOT | ENTSO-E |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("static_composite", "adaptive_composite"):
            for ref, display in [
                ("history", "Historical error ranks"),
                ("joint_control", "Selected joint control"),
                ("any_control", "Selected unrestricted control"),
                ("rank_net", "Direct neural rank calibration"),
                ("static_ramp", "Static ramp-only pool"),
                ("static_composite", "Static three-target pool"),
            ]:
                if method == ref:
                    continue
                g = (
                    df[(df.prior == prior) & (df.method == method) & (df.ref == ref)]
                    .set_index("task")
                    .reindex(names)
                )
                row = [method.split("_")[0].title(), display]
                for r in g.itertuples():
                    mark = "\\*" if r.high < 0 or r.low > 0 else ""
                    row.append(f"{r.skill:+.2f}{mark}")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    (HERE / "ramp_results.md").write_text("\n".join(lines) + "\n")

    print(
        tab.query(
            "method in ('static_composite','adaptive_composite') and ref in ('history','rank_net','joint_control','any_control','static_ramp')"
        )
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    summary()
