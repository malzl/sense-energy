"""Separate the changes in loss at a fixed target for three input choices."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "results/experiments/icml_comparison"


def results():
    v = OUT / "observed"
    obs = pd.read_csv(v / "proenfo.csv")
    kdd = pd.read_csv(v / "kdd_coarse.csv")
    rows = []

    def add(src, name, metric, raw, repeated, original):
        assert np.isfinite([raw, repeated, original]).all() and min(raw, repeated, original) > 0
        rows.append(
            dict(
                source=src,
                model=name,
                metric=metric,
                coarse=raw,
                repeat=repeated,
                original=original,
                encoding=100 * (1 - repeated / raw),
                extra_detail=100 * (repeated - original) / raw,
                total=100 * (1 - original / raw),
                original_vs_repeated=100 * (1 - original / repeated),
            )
        )

    for (model, src, metric), group in obs.groupby(["model", "source", "metric"]):
        s = group.set_index("factor").score
        add(src, model, metric, s[1], s[3], s[0])
    for key, label in (("crps_sum", "crps"), ("error_coarse", "mae")):
        s = kdd[kdd.metric == key].set_index("label").score
        for model in ["timesfm-2.5", "timesfm-3"]:
            add("kdd_134", model, label, s[model + "_30T"], s[model + "_repeat"], s[model + "_10T"])
    for src in ["sense", "uci"]:
        d = pd.read_csv(OUT / "overlap" / f"units_{src}.csv")
        for (metric, arm), a in d[d.kind.str.startswith("score_")].groupby(["metric", "arm"]):
            s = a.set_index("kind").estimate
            add(
                src,
                "bolt_tiny_" + arm,
                metric,
                s["score_coarse"],
                s["score_repeated"],
                s["score_original"],
            )
    results = pd.DataFrame(rows)
    assert len(results) == 44
    np.testing.assert_allclose(results.encoding + results.extra_detail, results.total, atol=1.0e-10)
    results.to_csv(OUT / "decomposition.csv", index=False)
    print(results[results.metric == "crps"].round(3).to_string(index=False))


if __name__ == "__main__":
    results()
