"""Diagnostic comparisons for native and repeated 30-minute input on shared targets."""

from itertools import permutations

import numpy as np
import pandas as pd
from common import OUT

MODELS = ["timesfm-2.5", "timesfm-3"]


def load(n):
    v = pd.concat([pd.read_csv(OUT / f"kdd_{m}_{n}.csv") for m in MODELS])
    assert not v.duplicated(["model", "site", "window", "freq", "arm"]).any()
    assert v.groupby(["model", "freq", "arm"]).size().eq(10 * n).all()
    return v


def compare(v):
    assert set(v.arm) == {"coarse_history", "native"}
    v = v.copy()
    v["condition"] = np.where(v.arm == "coarse_history", "repeat", v.freq)
    v["label"] = v.model + "_" + v.condition

    def tab(key):
        return v.pivot(index=["window", "site"], columns="label", values=key).sort_index()

    count = tab("count_coarse")
    assert count.shape == (1340, 6) and count.nunique(axis=1).eq(1).all()
    totals = count.groupby(level=0).sum()
    assert totals.min().min() > 0
    # Resample shared forecast origin blocks of length 2 (four days) and retain the whole farm.
    rng = np.random.default_rng(10863)
    w = rng.exponential(size=(9999, 5)).repeat(2, axis=1)
    records = []
    pairs = []
    for field in ["crps_sum", "error_coarse"]:
        loss = tab(field)
        assert np.isfinite(loss).all().all()
        scores = loss.sum() / count.sum()
        by_origin = loss.groupby(level=0).sum() / totals
        per_site = loss.groupby(level=1).sum() / count.groupby(level=1).sum()
        for key in scores.index:
            records.append(
                dict(
                    metric=field,
                    label=key,
                    target_slots=int(count[key].sum()),
                    score=scores[key],
                    origins=len(totals),
                    series=len(per_site),
                )
            )
        windows = loss.groupby(level=0).sum()
        for model, ref in permutations(scores.index, 2):

            def reduction(a, b):
                return 100 * (1 - a / b)

            gain = reduction(scores[model], scores[ref])
            b = reduction(w @ windows[model].to_numpy(), w @ windows[ref].to_numpy())
            lo, hi = np.percentile(b, [2.5, 97.5])
            leave = reduction(loss[model].sum() - windows[model], loss[ref].sum() - windows[ref])
            pairs.append(
                dict(
                    metric=field,
                    first=model,
                    second=ref,
                    reduction=gain,
                    low=lo,
                    high=hi,
                    window_wins=(by_origin[model] < by_origin[ref]).sum(),
                    series_wins=(per_site[model] < per_site[ref]).sum(),
                    all_series_both_finite=(np.isfinite(per_site[model] + per_site[ref])).sum(),
                    loo_low=leave.min(),
                    loo_high=leave.max(),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "kdd_coarse.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "kdd_pairs.csv", index=False)
    print(pd.DataFrame(records).round(3).to_string(index=False))
    print(pd.DataFrame(pairs).query("metric=='crps_sum'").round(2).to_string(index=False))


if __name__ == "__main__":
    pilot = load(16)
    full = load(134)
    # The pilot and census use the same local conditioning, with possibly different batch padding.
    ids = ["model", "freq", "arm", "window", "site"]
    both = pilot.merge(full, on=ids, validate="1:1")
    assert len(both) == 960
    print("Maximum CRPS discrepancy in the paired pilot", abs(both.crps_x - both.crps_y).max())
    cols = ["crps", "sql_common", "mase"] + ["crps_" + str(k) for k in range(4)]
    for v, n in [(pilot, 16), (full, 134)]:
        means = v.groupby(["model", "freq", "arm"])[cols].mean()
        means.to_csv(OUT / f"kdd_metrics_{n}.csv")
        print(means.round(4))
    compare(full)
