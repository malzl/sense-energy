"""Numerical, chronology and aggregate checks. Pass --synthetic for no data."""

import sys

from controls import HERE, T, check, np, pd, recede
from evaluate import check_causal, rolling
from learn import features
from policy import BASE_DIM


def synthetic():
    check()
    rng = np.random.default_rng(413)
    paths = rng.uniform(0.0, 2.0, (48, 28, T))
    y = rng.uniform(0.0, 2.0, (48, T))
    mu = paths.mean(1)
    for lag in (True, False):
        check_causal(y, lambda z, use=lag: recede(paths, mu, z, 0.75, 0.9, 0.0, use))
    check_causal(y, lambda z: rolling(mu, z, 0.75, 0.9))
    m = pd.DataFrame({"week": np.arange(48) % 7})
    observed = features(m, paths, y, True)
    future = y.copy()
    future[np.triu_indices(48)] = 1.0e3
    changed = features(m, paths, future, True)
    np.testing.assert_array_equal(observed[np.tril_indices(48)], changed[np.tril_indices(48)])
    np.testing.assert_array_equal(observed[:, :, :BASE_DIM], changed[:, :, :BASE_DIM])
    # Unshifted deterministic forecasts with no feedback attain their
    # own perfect-foresight water-filling bound when scored against themselves.
    plans = rolling(mu, y, 0.0, 0.0)
    floor = (mu - plans).max(1)
    z = np.sort(mu, axis=1)[:, ::-1]
    direct = np.maximum(z[:, 0] - 0.2, ((z.cumsum(1) - 0.8) / np.arange(1, 49)).max(1))
    np.testing.assert_allclose(floor, direct, atol=1.0e-10, rtol=0.0)
    print("Synthetic prefix, dose, water-filling and suffix-value checks passed.")


def verify(domain):
    files = [f"results_{domain}", f"matched_results_{domain}"]
    main, matched = [pd.read_csv(HERE / (s + ".csv")) for s in files]
    for tab in (main, matched):
        assert not tab.duplicated(["method", "sample", "ref"]).any()
        assert (tab["low"] <= tab["high"]).all()
        np.testing.assert_allclose(tab["mean"] - tab.ref_mean, tab["diff"], atol=1.0e-10, rtol=0.0)
    for sample in main["sample"].unique():
        counts = {
            "nhs": (21240, 77, 18, 23),
            "electricity": (23232, 64, 64, 27),
            "redset": (1866, 63, 63, 3),
        }
        case = (3043, 11, 7, 23) if sample == "acute" else counts[domain]
        for tab in (main, matched):
            assert (
                tab[tab["sample"] == sample][["N", "series", "clusters", "blocks"]].to_numpy()
                == case
            ).all()
        keys = ["mean", "ref_mean", "diff", "low", "high"]

        def row(tab, sample=sample, keys=keys):
            return (
                tab[
                    (tab["sample"] == sample)
                    & (tab.method == "conditioned_policy")
                    & (tab.ref == "rolling")
                ]
                .iloc[0][keys]
                .astype(float)
            )

        np.testing.assert_allclose(row(main), row(matched), atol=1.0e-9, rtol=0.0)
        scores = main[(main["sample"] == sample) & (main.ref == "all_blocks")].set_index("method")[
            "mean"
        ]
        assert scores["oracle"] >= scores.max() - 1.0e-8
        for model in ["conditioned_policy", "open_policy"]:
            # Convexity of the residual peak bounds the benefit of averaging commands.
            mean_fit = np.mean([scores[model + "_" + str(seed)] for seed in (413, 103, 1709)])
            assert scores[model] + 1.0e-7 >= mean_fit
    for name, key in [
        ("controls", "name"),
        ("rolling", None),
        ("policy", "condition"),
        ("learn", "condition"),
        ("matched", None),
    ]:
        table = pd.read_csv(HERE / (name + "_validation_" + domain + ".csv"))
        groups = [table] if key is None else [z for _, z in table.groupby(key)]
        for group in groups:
            assert (
                group.chosen.sum() == 1
                and group.loc[group.chosen, "mean"].iloc[0] == group["mean"].max()
            )
    tails = pd.read_csv(HERE / f"tails_{domain}.csv").set_index(["sample", "method"])
    pairs = pd.read_csv(HERE / f"pairs_{domain}.csv")
    assert (
        tails.index.is_unique and not pairs.duplicated(["sample", "method", "ref", "metric"]).any()
    )
    assert (tails.worst_decile <= tails.p10 + 1.0e-10).all() and (
        tails.p10 <= tails["median"]
    ).all()
    assert (tails.at_least_5_pct >= tails.at_least_10_pct - 1.0e-10).all()
    assert (tails.at_least_10_pct >= tails.at_least_15_pct - 1.0e-10).all()
    assert ((tails.at_least_5_pct + tails.zero_pct) <= 100.0 + 1.0e-10).all()
    for r in pairs.itertuples():
        assert r.low <= r.high
        if r.estimand == "difference":
            first = tails.loc[(r.sample, r.method), r.metric]
            second = tails.loc[(r.sample, r.ref), r.metric]
            np.testing.assert_allclose(
                [r.mean, r.ref_mean, r.diff], [first, second, first - second], atol=1.0e-8, rtol=0.0
            )
    print(domain, "aggregate, delay, validation and independent refit checks passed")


if __name__ == "__main__":
    synthetic()
    if "--synthetic" not in sys.argv:
        for domain in sys.argv[1:] or ["nhs", "electricity", "redset"]:
            verify(domain)
