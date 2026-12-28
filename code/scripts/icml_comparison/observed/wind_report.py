"""Summarise the dependence bounds. All resampling keeps turbines together."""

import numpy as np
import pandas as pd
from common import OUT


def report():
    directory = OUT.parent / "coupling"
    df = pd.read_csv(directory / "wind.csv")
    assert df.discrepancy.max() < 1e-8
    w = np.random.default_rng(10863).exponential(size=(9999, 5)).repeat(2, axis=1)
    results = []
    for arm, frame in df.groupby("arm"):
        t = frame.pivot(
            index=["window", "site"], columns="model", values=["n", "lower", "score", "upper"]
        )
        assert len(t) == 1340 and (t.n.nunique(axis=1) == 1).all() and (t.n.sum() == 127933).all()

        def gap(t):
            return 100 * (1 - t.upper["timesfm-2.5"] / t.lower["timesfm-3"])

        z = t.groupby(level=0).sum()
        draws = gap(pd.DataFrame(w @ z.values, columns=z.columns))
        result = dict(
            arm=arm,
            gap=gap(t.sum()),
            wins_windows=(gap(z) > 0).sum(),
            wins_sites=(gap(t.groupby(level=1).sum()) > 0).sum(),
            min_window=gap(z).min(),
            min_site=gap(t.groupby(level=1).sum()).min(),
            low=draws.quantile(0.025),
            high=draws.quantile(0.975),
        )
        for (measure, model), val in t.sum().items():
            if measure != "n":
                result[measure + "_" + model] = val / t.n[model].sum()
        results.append(result)
    tab = pd.DataFrame(results)
    tab.to_csv(directory / "wind_summary.csv", index=False)
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    report()
