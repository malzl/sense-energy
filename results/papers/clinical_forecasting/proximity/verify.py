"""Reconcile aggregate contrasts, matched samples and the supplementary table on peak calibration."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SLOTS = 1199016


def read(name):
    return pd.read_csv(HERE / f"{name}.csv")


def check_samples():
    for name in ("calibration_temp", "calibration_flag", "pooling", "peers/comparison"):
        rows = read(name)
        assert rows.sites.eq(77).all() and rows.draws.eq(3999).all()
        assert rows["observations" if "observations" in rows else "slots"].eq(SLOTS).all()
        np.testing.assert_allclose(rows.crps - rows.reference_crps, rows.change, atol=1e-10)
    assert read("trees/scores").test_rows.eq(SLOTS).all()
    assert read("trust_paths/diagnostics").trust_days.eq(1924).all()
    assert read("pooling_validation").sort_values("crps").iloc[0].weight == 1
    dep = read("dependence").query("group == 'all'").set_index("inputs")
    assert dep.pairs.eq(2924).all()
    np.testing.assert_allclose(
        dep.loc["temp", "mean"] - dep.loc["flag", "mean"], dep.loc["temp_minus_flag", "mean"]
    )
    for _, rows in read("simultaneous").groupby(["inputs", "selection", "k"]):
        assert rows.sites.eq(77).all() and rows.matched_slots.eq(rows.matched_slots.iloc[0]).all()
        v = rows.set_index("metric").value
        np.testing.assert_allclose(v.learned - v.near, v.difference)
        np.testing.assert_allclose(v.learned_excess - v.near_excess, v.excess_difference)
        np.testing.assert_allclose(
            v.difference - (v.learned_base - v.near_base), v.excess_difference
        )


def check_peaks():
    data = read("conditional_peaks")
    np.testing.assert_allclose(data.estimate - data.base, data.change, atol=1e-10)
    for (target, arm, metric, block), rows in data.groupby(["target", "inputs", "metric", "block"]):
        n, train, test = (77, 23640, 21240) if target == "site" else (12, 2579, 1924)
        assert rows.units.eq(n).all() and rows.training_days.eq(train).all()
        assert rows.test_days.eq(test).all() and rows.dates.eq(311).all()
        if block == 14:
            assert rows.draws.eq(3999).all()
        original = rows[rows.reference == "original"].set_index("model")
        assert original.base.eq(original.base.iloc[0]).all()
        scores = original.estimate.to_dict()
        scores["original"] = original.base.iloc[0]
        np.testing.assert_allclose(rows.estimate, rows.model.map(scores))
        np.testing.assert_allclose(rows.base, rows.reference.map(scores))
        if metric == "crps" and target == "trust":
            paths = read("trust_paths/scores").query("target=='daily_peak' and method=='empirical'")
            row = paths.set_index("arm").loc["temperature" if arm == "temp" else "flag"]
            np.testing.assert_allclose(scores["original"], row.crps, atol=1.0e-7)
    return data.query("block==14 and inputs=='temp' and reference=='original'")


def check_table(data):
    tex = HERE.parent / "shared_results.tex"
    names = {
        "original": "Original forecast",
        "constant_local": "Local intercepts only",
        "profile_local": "Separate slopes",
        "shared_slopes": "Common slopes",
        "other_slopes": "Slopes from other trusts",
    }
    for kind in ("site", "trust"):
        rows = data[data.target == kind].set_index(["model", "metric"])
        for model, label in names.items():
            first = model == "original"
            name = "constant_local" if first else model
            v = rows.loc[name]
            scores = v.base if first else v.estimate
            delta = v.loc["crps"]

            def texnum(x):
                return "$" + f"{x:.3f}" + "$" if x < 0 else f"{x:.3f}"

            interval = (
                "---"
                if first
                else f"{-delta.change:.3f} [{texnum(-delta.hi)}, {texnum(-delta.lo)}]"
            )
            line = f"{label} & {scores.crps:.2f} & {interval} & {scores.coverage:.1f} & {scores.width:.1f}"
            if tex.is_file():
                assert line in tex.read_text(), line
            print(kind, line)


if __name__ == "__main__":
    check_samples()
    check_table(check_peaks())
    print("All checks passed.")
