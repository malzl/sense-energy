"""Retrospective selection of a step count on earlier non-overlapping forecast windows."""

from common import OUT
import numpy as np
import pandas as pd


def compare():
    dest = OUT.parent / "coupling"
    original = pd.read_csv(dest / "kdd_factors_window.csv")
    v = pd.read_csv(dest / "wind_models_windows.csv")
    v = v[(v.turbines == 134) & (v.arm != "original")].copy()
    v["crps_sum"] = v.score * v.targets
    v["count_coarse"] = v.targets
    wind = pd.concat([original, v[original.columns]]).assign(source="KDD")
    assert len(wind) == 200 and (wind.groupby("window").count_coarse.nunique() == 1).all()
    z = pd.read_csv(OUT / "proenfo_losses.csv")
    el = (
        z[z.factor > 0]
        .groupby(["source", "model", "factor", "issue"])
        .crps.agg(crps_sum="sum", count_coarse="count")
        .reset_index()
        .rename(columns={"issue": "window"})
    )
    results = []
    for (source, m), group in pd.concat([wind, el]).groupby(["source", "model"]):

        def matrix(name):
            return group.pivot(index="window", columns="factor", values=name)

        score = matrix("crps_sum")
        n = matrix("count_coarse")
        assert (
            score.shape in [(10, 4), (20, 4)]
            and score.notna().all().all()
            and (n.nunique(axis=1) == 1).all()
        )
        split = len(score) // 2
        before = score.iloc[:split].sum() / n.iloc[:split].sum()
        after = score.iloc[split:].sum() / n.iloc[split:].sum()
        chosen = before.idxmin()
        results.append(
            dict(
                source=source,
                model=m,
                first=split,
                second=split,
                selected=chosen,
                latest_best=after.idxmin(),
                direct=after[1],
                tuned=after[chosen],
                gain=100 * (1 - after[chosen] / after[1]),
                n=n.iloc[split:, 0].sum(),
            )
        )
    result = pd.DataFrame(results)
    prior = pd.read_csv(OUT / "prior_windows.csv")
    np.testing.assert_allclose(
        result[result.source != "KDD"].gain,
        prior[prior.source != "kdd_16"].sort_values(["source", "model"]).gain,
    )
    result.to_csv(dest / "selection.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    compare()
