"""Align and verify all comparisons in this exploratory analysis."""

from pathlib import Path
import numpy as np
import pandas as pd

C = Path(__file__).resolve().parent
TASKS = {
    "nhs": "SENSE",
    "electricity": "Portugal",
    "redset": "Redset 30 min",
    "fev_entsoe_15T": "ENTSO-E 15 min",
    "fev_redset_15T": "Redset 15 min",
    "fev_redset_1H": "Redset 1 h",
    "fev_solar_with_weather_15T": "Solar 15 min",
    "fev_solar_with_weather_1H": "Solar 1 h",
}


def row(df, method, ref="history", metric="nine"):
    r = df.loc[(df["method"] == method) & (df["ref"] == ref) & (df["metric"] == metric)]
    assert len(r) == 1, (method, ref, metric, len(r))
    return r.iloc[0]


def aggregate(task):
    home = C / "learn" / task
    comp = pd.read_csv(home / "test.csv")
    endpoint = pd.read_csv(home / "endpoint_test.csv")
    raw = pd.read_csv(home / "ablation.csv")
    wd = pd.read_csv(C / "weekday" / ("paired_" + task + ".csv"))
    ctrl = pd.read_csv(C / "controls" / (task + ".csv"))
    check = (
        pd.read_csv(C / "controls" / ("check_" + task + ".csv"))
        .query("method=='coordinates'")
        .iloc[0]
    )
    val = pd.read_csv(home / "validation.csv")
    opts = pd.read_csv(home / "selected.csv")
    e_val = pd.read_csv(home / "endpoint_validation.csv")
    e_opt = pd.read_csv(home / "endpoint_selected.csv")
    assert len(val) == 180 and len(e_val) == 45 and len(opts) == 4 and len(e_opt) == 1
    for v, m in [(val, opts), (e_val, e_opt)]:
        keys = ["input", "loss"] if len(m) > 1 else []
        r = v.groupby(keys + ["epoch", "weight"]).use.agg(["mean", "count"]).reset_index()
        assert (r["count"] == 3).all()
        win = r.sort_values(["mean", "epoch", "weight"], ascending=[False, True, True])
        win = win.drop_duplicates(keys) if keys else win.iloc[:1]
        z = m.merge(win, on=keys + ["epoch", "weight"])
        assert len(z) == len(m)
        np.testing.assert_allclose(z.use, z["mean"], atol=1.0e-10)
    archived = pd.read_csv(C.parent / "review_rerun/tables/selected_overview.csv")
    archived = archived[archived.task == task].set_index("method")
    ref = row(comp, "history")
    assert check.paths == 28 * ref.N and check.max_abs_error < 1.0e-10
    for a in ("nine", "four", "joint_0", "joint_5", "joint"):
        for method in ("history", "nested", "direct", "separate", "alternative"):
            target = archived.loc[method, a]
            for t in (comp, endpoint):
                assert abs(row(t, method, metric=a)["mean"] - target) < 1.0e-6
        for suff in ("", "_alone"):
            assert (
                abs(
                    row(raw, "augmented" + suff, metric=a)["mean"]
                    - row(comp, "augmented_separate" + suff, metric=a)["mean"]
                )
                < 1.0e-6
            )
    for frame in [comp, endpoint, raw, wd, ctrl]:
        assert np.allclose(
            frame.query("metric=='nine' and ref=='history'")["ref_mean"],
            ref["mean"],
            atol=1.0e-9,
            rtol=0.0,
        )
    assert np.isclose(row(ctrl, "coordinates")["diff"], 0.0, atol=1.0e-9)
    seedmeans = pd.read_csv(home / "seeds.csv").groupby("model").nine.mean()
    for model, mean in seedmeans.items():
        assert abs(row(comp, model)["mean"] - mean) < 1.0e-7
    panels = {
        "task": task,
        "panel": TASKS[task],
        "n": int(ref.N),
        "series": int(ref.series),
        "blocks": int(ref.blocks),
    }
    parts = []
    for src, frm in [
        ("matched", comp),
        ("factorised", endpoint),
        ("ablation", raw),
        ("weekday", wd),
        ("truncated", ctrl),
    ]:
        parts.append(frm.assign(experiment=src))
    study = [
        (comp, "history"),
        (wd, "selected"),
        (comp, "direct"),
        (comp, "nested"),
        (comp, "separate"),
        (comp, "compact_value"),
        (comp, "compact_separate"),
        (endpoint, "endpoint"),
        (raw, "raw"),
        (comp, "augmented_value"),
        (comp, "augmented_separate"),
    ]
    compact = {}
    for frame, name in study:
        for metric in ["nine", "joint_0", "joint"]:
            compact[("weekday" if name == "selected" else name) + "_" + metric] = row(
                frame, name, metric=metric
            )["mean"]
    for name in ("zero_1", "zero_2", "zero_4", "floor_4", "coordinates"):
        compact[name + "_nine"] = row(ctrl, name)["mean"]
    comparisons = []
    for description, table, name, base in [
        ("remove_raw_span_target", comp, "compact_separate", "augmented_separate"),
        ("remove_raw_value_target", comp, "compact_value", "augmented_value"),
        ("span_vs_value_compact", comp, "compact_separate", "compact_value"),
        ("span_vs_value_augmented", comp, "augmented_separate", "augmented_value"),
        ("add_compressed_to_raw", raw, "augmented", "raw"),
        ("compact_vs_reference", comp, "compact_separate", "history"),
        ("compact_vs_original_spans", comp, "compact_separate", "separate"),
        ("augmented_vs_reference", comp, "augmented_separate", "history"),
        ("augmented_vs_original_spans", comp, "augmented_separate", "separate"),
        ("factorised_vs_reference", endpoint, "endpoint", "history"),
        ("factorised_vs_original_spans", endpoint, "endpoint", "separate"),
        ("nested_vs_direct", comp, "nested", "direct"),
        ("nested_vs_separate", comp, "nested", "separate"),
        ("weekday_vs_reference", wd, "selected", "history"),
        ("top_four_vs_reference", ctrl, "zero_4", "history"),
    ]:
        for metric in ["nine", "joint_0", "joint"] if table is not ctrl else ["nine"]:
            a = row(table, name, base, metric)
            comparisons.append(
                dict(
                    **panels,
                    comparison=description,
                    metric=metric,
                    estimated=a["mean"],
                    reference=a.ref_mean,
                    delta=a["diff"],
                    low=a.low,
                    high=a.high,
                )
            )
    return dict(**panels, **compact), pd.DataFrame(comparisons), pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    summaries, comparisons, allrows = zip(*(aggregate(task) for task in TASKS))
    df = pd.DataFrame(summaries)
    assert df.n.sum() == 49138
    df.to_csv(C / "summary.csv", index=False)
    paired = pd.concat(comparisons, ignore_index=True)
    paired.to_csv(C / "contrasts.csv", index=False)
    pd.concat(allrows, ignore_index=True).to_csv(C / "all_results.csv", index=False)
    print(df[["panel"] + [n for n in df if n.endswith("_nine")]].round(3).to_string(index=False))
    print(
        paired.query("metric=='nine'")
        .groupby("comparison")[["delta", "low", "high"]]
        .apply(
            lambda d: pd.Series(
                dict(
                    positive=(d.delta > 0).sum(),
                    above_zero=(d.low > 0).sum(),
                    below_zero=(d.high < 0).sum(),
                )
            )
        )
        .to_string()
    )
