"""Exploratory paired cluster intervals for the simulated site interventions.

The cutoffs transferred from 2024 are re-estimated on each trust resample.
Intervals for empirical ROC estimates use resampled test-year negative scores.
No site level information leaves memory.
"""

import numpy as np
import pandas as pd
from detector import HERE, detect, site_data

N = 3999
METHODS = [
    "hourly GLS",
    "hourly",
    "daily adjusted",
    "daily ridge",
    "weekday shift",
    "hourly donor GLS",
    "adaptive",
    "shape",
]
SHAPES = ["local", "mixed", "flat", "national", "independent", "physical", "neighbour"]


def interval(values):
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return dict(estimate=values[0], lo=lo, hi=hi)


def threshold(controls, weights, prob):
    order = np.argsort(controls)
    cum = weights[:, order].cumsum(axis=1)
    ix = (cum < prob * cum[:, [-1]]).sum(axis=1)
    return controls[order][ix]


def run(pool, group, expected, year_test=2026, shapes=SHAPES):
    ref = pool[pool.method == METHODS[0]]
    test = ref[(ref.year == year_test) & (ref.dose == 0)]
    cal = ref[(ref.year == 2024) & (ref.dose == 0)]
    n = len(test)
    labels = np.union1d(test.trust.unique(), cal.trust.unique())
    t = np.searchsorted(labels, test.trust.to_numpy())
    c = np.searchsorted(labels, cal.trust.to_numpy())
    rng = np.random.default_rng(7441)
    wt = np.vstack([np.ones(len(labels)), rng.exponential(size=(N, len(labels)))])
    weights = wt[:, t]
    weights /= weights.sum(axis=1, keepdims=True)
    J = np.eye(len(labels))[t]
    pairs = (t[:, None] != t[None, :]).astype(float)

    def norm(a):
        return ((wt @ (J.T @ a @ J)) * wt).sum(axis=1)

    pair_total = norm(pairs)
    values = {}
    for model in METHODS:
        frame = pool[pool.method == model]
        data = frame[(frame.year == 2024) & (frame.dose == 0)]
        np.testing.assert_array_equal(cal.trust, data.trust)
        earlier = data.score.to_numpy()
        cut = np.zeros((N + 1, len(labels)))
        # A fixed probability in each training fold reproduces the original
        # 'higher' sample quantile. The selected index is ceil(.95*(n-1)).
        for k in np.unique(t):
            keep = c != k
            p = (np.ceil(0.95 * (keep.sum() - 1)) + 0.5) / keep.sum()
            cut[:, k] = threshold(earlier[keep], wt[:, c[keep]], p)
            np.testing.assert_allclose(cut[0, k], np.quantile(earlier[keep], 0.95, method="higher"))
        cut = cut[:, t]
        nulls = frame[(frame.year == year_test) & (frame.dose == 0)]
        np.testing.assert_array_equal(test.trust, nulls.trust)
        null = nulls.score.to_numpy()
        fixed = threshold(null, weights, 0.95)[:, None]

        def rate(b, w=weights):
            return 100 * (b * w).sum(axis=1)

        false = rate(null > cut)
        for shape in shapes:
            d = frame[(frame.year == year_test) & (frame.dose == 2) & (frame["shape"] == shape)]
            np.testing.assert_array_equal(null, d.null.to_numpy())
            np.testing.assert_array_equal(test.trust, d.trust)
            injected = d.score.to_numpy()
            kernel = ((injected[:, None] > null) + 0.5 * (injected[:, None] == null)) * pairs
            roc = norm(kernel) / pair_total
            # Average sensitivity over all attainable rates up to 10%.
            # Unlike the pairwise AUC, this empirical ROC uses every site
            # on both sides, as does the fixed five percent comparison.
            order = np.argsort(null)[::-1]
            cum = weights[:, order].cumsum(axis=1)
            widths = np.minimum(weights[:, order], np.maximum(0.0, 0.1 - (cum - weights[:, order])))
            np.testing.assert_allclose(widths.sum(axis=1), 0.1)
            scores = (injected[:, None] > null[order]) + 0.5 * (injected[:, None] == null[order])
            partial = ((weights @ scores) * widths).sum(axis=1) / 0.1
            fixed_rate = rate(injected > fixed)
            recovered = rate(injected > cut)
            z = expected.loc[group, model, shape]
            np.testing.assert_allclose(
                [fixed_rate[0], recovered[0], false[0]],
                100 * z[["fixed_detected", "detected", "untouched"]].to_numpy(dtype=float) / n,
            )
            np.testing.assert_allclose(roc[0], z.auc, atol=1e-6)
            values[model, shape] = dict(
                auc=roc,
                mean_sensitivity_to_ten_pct=100 * partial,
                flag_pct=false,
                detected_pct=recovered,
                net_pct=recovered - false,
                at_five_pct=fixed_rate,
            )
    out = []
    for (model, shape), d in values.items():
        labels = dict(group=group, sites=n, trusts=len(np.unique(t)), dose=2, injection=shape)
        for metric, vals in d.items():
            out.append(dict(**labels, metric=metric, method=model, minus="none", **interval(vals)))
            if model != METHODS[0]:
                out.append(
                    dict(
                        **labels,
                        metric=metric,
                        method=METHODS[0],
                        minus=model,
                        **interval(values[METHODS[0], shape][metric] - vals),
                    )
                )
    return out


if __name__ == "__main__":
    data = site_data()
    stats = pd.DataFrame([row for b in data if not b["listed"] for row in detect(b)])
    expected = pd.read_csv(HERE / "detector.csv")
    expected = expected[expected.dose == 2].set_index(["group", "method", "injection"])
    df = pd.DataFrame(
        run(stats, "all", expected) + run(stats[stats.stable], "stable zero solar", expected)
    )
    df.to_csv(HERE / "uncertainty.csv", index=False, float_format="%.7g")
    print(df[(df.group == "all") & (df.minus == "hourly")].round(3).to_string(index=False))
