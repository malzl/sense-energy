"""Audit paired scores and write concise comparisons across additional weekly panels."""

from controls import HERE, check, np, pd

PANELS = (
    ("neso", "full", "Great Britain"),
    ("neso", "last260", "GB last 260"),
    ("neso", "last40", "GB last 40"),
    ("europe", "full", "Europe"),
)
BASES = (
    "history",
    "joint_control",
    "scalar",
    "smooth",
    "static_composite",
    "free_joint_fit",
    "free_smooth",
    "free_twice",
)


def summarize():
    rows = []
    costs = []
    recheck = {}
    single = pd.read_csv(HERE / "single.csv")
    for task, period, name in PANELS:
        if task not in recheck:
            recheck[task] = pd.read_csv(HERE / f"{task}_controls.csv")
            check(task, recheck[task])
        d = recheck[task]
        d = d[d.period == period]
        a = pd.read_csv(HERE / f"{task}_cost.csv").query("period==@period").set_index("method")
        assert a.loc[a.index.str.startswith("protected"), "changed_fraction"].eq(0.0).all()

        def score(method, metric, ref, d=d):
            s = d[(d.method == method) & (d.ref == ref) & (d.metric == metric)]
            assert len(s) == 1
            return s.iloc[0]

        for cap in (0, 5, 20):
            method = f"protected{cap}_joint_fit"
            assert score(method, "peak", "history")["diff"] == 0.0
            ref_single = single[
                (single.task == task) & (single.period == period) & (single.power == cap / 100)
            ]
            assert len(ref_single) == 1
            one = ref_single.iloc[0]
            r = score(method, "ramp", "history")
            np.testing.assert_allclose(r["mean"], one["mean"], rtol=0.0, atol=1.0e-10)
            rows.append(
                dict(
                    panel=name,
                    task=task,
                    period=period,
                    cap_percent=cap,
                    ref="protected_single",
                    source=one.selected,
                    N=r.N,
                    blocks=r.blocks,
                    series=r.series,
                    ramp_crps=one["mean"],
                    ref_crps=one.ref_mean,
                    skill=one.skill,
                    diff=one["diff"],
                    low=one.low,
                    high=one.high,
                    won=one.won,
                    lost=one.lost,
                )
            )
            for ref in BASES:
                r = score(method, "ramp", ref)
                actual_name = r.ref_source
                rows.append(
                    dict(
                        panel=name,
                        task=task,
                        period=period,
                        cap_percent=cap,
                        ref=ref,
                        source=actual_name,
                        N=r.N,
                        blocks=r.blocks,
                        series=r.series,
                        ramp_crps=r["mean"],
                        ref_crps=r.ref_mean,
                        skill=r.skill,
                        diff=r["diff"],
                        low=r.low,
                        high=r.high,
                        won=r.negative,
                        lost=r.positive,
                    )
                )
        for method in (
            "history",
            "free_smooth",
            "free_twice",
            "free_joint_fit",
            "protected0_joint_fit",
            "protected5_joint_fit",
            "protected20_joint_fit",
        ):
            fields = dict(panel=name, task=task, period=period, method=method)
            for metric in ("ramp", "peak", "total"):
                row = score(method, metric, "history")
                fields.update(
                    {
                        metric: row["mean"],
                        metric + "_skill": row.skill,
                        metric + "_low": row.low,
                        metric + "_high": row.high,
                    }
                )
            for k in ("peak_w1", "changed_fraction"):
                fields[k] = 0.0 if method == "history" else a.loc[method, k]
            costs.append(fields)
    table = pd.DataFrame(rows)
    cost = pd.DataFrame(costs)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(HERE / "paired.csv", index=False)
    cost.to_csv(HERE / "price.csv", index=False)
    text = [
        "# Weekly load forecasts with protected peaks",
        "",
        "The first table reports the percentage reduction in ramp CRPS relative to each comparator. Each row represents a static mixture that protects the weekly peak for any reduction of up to the stated fraction of mean load over the previous four weeks. The ramp is the largest absolute change between adjacent hours. A positive value favours the protected forecast. An asterisk marks a paired 95% interval for the score difference that excludes zero. The two shorter British periods overlap the full period.",
        "",
        "The selected joint, scalar and protected alternatives each minimise validation CRPS in their own group. The final two columns give one and two smoothing sweeps without any restrictions on the peak.",
        "",
        "| Panel | Protection | Historical ranks | Selected joint | Selected scalar | Selected protected | Unconstrained mixture | One sweep | Two sweeps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (name, cap), g in table.groupby(["panel", "cap_percent"], sort=False):
        x = g.set_index("ref")
        line = [name, f"{cap}%"]
        for ref in (
            "history",
            "joint_control",
            "scalar",
            "protected_single",
            "free_joint_fit",
            "free_smooth",
            "free_twice",
        ):
            r = x.loc[ref]
            mark = "\\*" if r.low > 1.0e-12 or r.high < -1.0e-12 else ""
            line.append(f"{r.skill:+.2f}{mark}" if abs(r.skill) >= 0.005 else "0.00")
        text.append("| " + " | ".join(line) + " |")
    text += [
        "",
        "The second table compares ramp and peak CRPS with the original joint forecast. Scores are in percentage points of the mean load over the previous four weeks. The final column reports the mean first Wasserstein distance between the original and revised peak distributions on that scale. The mean is over weekly origins per series with equal weight per series.",
        "",
        "| Panel | Method | Ramp CRPS | Peak CRPS | Peak distance |",
        "|---|---|---:|---:|---:|",
    ]
    for r in cost.itertuples():
        names = {
            "history": "Historical ranks",
            "free_joint_fit": "Unconstrained mixture",
            "free_smooth": "One sweep",
            "free_twice": "Two sweeps",
            "protected0_joint_fit": "Protect 0%",
            "protected5_joint_fit": "Protect 5%",
            "protected20_joint_fit": "Protect 20%",
        }
        text.append(
            f"| {r.panel} | {names[r.method]} | {r.ramp:.3f} | {r.peak:.3f} | {r.peak_w1:.3f} |"
        )
    (HERE / "results.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    summarize()
