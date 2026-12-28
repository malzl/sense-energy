"""Independent arithmetic checks against stored manuscript tables and private aggregate files."""

from pathlib import Path
import numpy as np
import pandas as pd
import shutil

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/recall/transfer_views"
DOC = ROOT / "results/papers/icml_forecast_followup"
BASE = ROOT / "results/papers/icml_forecast_audit/replication/tables"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def run():
    primary = pd.read_csv(BASE / "issue_values.csv").set_index(
        ["src", "model", "arm", "metric", "extra"]
    )
    d = read("decomposition").pivot(
        index=["source", "model", "method"], columns="metric", values="value"
    )
    for s in ["sense", "uci"]:
        for m in ["bolt", "c2"]:
            select = lambda k, t=15, a="incumbent": primary.loc[(s, m, a, k, t), "mean"]
            for source, period in [("withheld", "held_loss"), ("later", "later_loss")]:
                line = d.loc[s, m, source]
                e = select(period, 0)
                mm = select(period)
                alt = select(period, 15, "midnight")
                np.testing.assert_allclose(
                    line[["early", "update", "midnight", "combined", "existing", "retrain"]].values,
                    [e, mm, alt, e - alt, e - mm, mm - alt],
                    atol=1.0e-6,
                )
                if source == "withheld":
                    np.testing.assert_allclose(line.reuse, select("lost"), atol=1.0e-6)
                    np.testing.assert_allclose(
                        line.reported, select("train_loss", 0) - select("train_loss"), atol=1.0e-6
                    )
            for a in ("uniform", "midnight", "incumbent", "native"):
                np.testing.assert_allclose(
                    d.loc[(s, m, a), "gap"], select("gap", 15, a), atol=1.0e-6
                )
    curves = read("curves")
    for arm in ["real", "repeat", "mask"]:
        v = curves[curves.arm == arm + "_gain"].pivot(
            index=["source", "model"], columns="extra", values="value"
        )
        print(arm, "retained at 7", np.round(100 * v[7].values / v[0].values, 1))
        if arm == "real":
            for (s, m), line in v.iterrows():
                np.testing.assert_allclose(
                    [primary.loc[(s, m, "incumbent", "gain", t), "mean"] for t in line.index],
                    line.values,
                    atol=1e-6,
                )
    a = read("all_models")
    grid = pd.read_csv(BASE / "grid_selected.csv")
    keys = ["model", "src", "schedule", "decay"]
    z = a.rename(columns=dict(arm="schedule", source="src")).merge(grid, on=keys, validate="1:1")
    assert len(z) == 5 * 28
    np.testing.assert_allclose(
        z[["early", "midnight", "existing", "gap_x"]],
        z[["later_early", "later_midnight", "later", "gap_y"]],
        rtol=2.0e-6,
        atol=1.0e-5,
    )
    assert len(a) == 6 * 28 and len(read("matched")) == 3 * 28
    assert len(read("matrix")) == 18 * 12 * 49
    assert len(read("gradient_cells")) == 6 * 12 * 49
    print("All checks passed")
    items = [
        "decomposition",
        "curves",
        "association",
        "matched",
        "all_models",
        "vs_random",
        "selected_by_time",
        "chosen",
        "single_time",
        "adaptation",
        "contrasts",
        "distance",
        "matrix",
        "timing",
        "seasonal",
        "gradient_prediction",
        "gradient_cells",
    ]
    for name in items:
        shutil.copyfile(OUT / (name + ".csv"), DOC / "tables" / (name + ".csv"))
    z = read("vs_random").pivot(
        index=["source", "model", "decay"], columns="metric", values="value"
    )
    for c in z.columns:
        print(c, round(z[c].median(), 2), int((z[c] < 0).sum()))
    print(
        z.groupby("model")[
            [
                "early",
                "late",
                "sampled_early",
                "sampled_late",
                "gap_early",
                "gap_balanced",
                "gap_random",
                "agree_early",
                "agree_balanced",
                "agree_random",
            ]
        ]
        .median()
        .round(1)
        .to_string()
    )
    print(read("selected_by_time"))


if __name__ == "__main__":
    run()
