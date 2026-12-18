"""Recompute the aggregate pairing and layout contrasts and check score tables."""

from pathlib import Path

import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parents[3] / "results/experiments/icml_scout/transfer"
CASES = {"sense": 815, "uci": 640, "seattle": 2261}


def check(source, tag):
    tab = pd.read_csv(DEST / f"{source}_{tag}.csv")
    assert tab.cases.eq(tab.cases.iloc[0]).all()
    if not tag.endswith("_prior"):
        assert tab.cases.iloc[0] == CASES[source]
    values = tab.drop_duplicates("model").set_index("model").crps
    assert (values > 0).all() and len(tab) == len(values) ** 2
    assert not tab.duplicated(["model", "reference"]).any()
    assert np.isfinite(tab[["gain", "lo", "hi"]]).all().all() and (tab.lo <= tab.hi).all()
    np.testing.assert_allclose(tab.crps, tab.model.map(values))
    np.testing.assert_allclose(
        tab.gain, 100 * (1 - tab.crps / tab.reference.map(values)), atol=1e-10
    )
    for count, total in [
        ("unit_wins", "units"),
        ("group_wins", "clusters"),
        ("date_wins", "dates"),
    ]:
        assert ((tab[count] >= 0) & (tab[count] <= tab[total])).all()
    return values


def pairing(source, name, tab):
    a = tab[name]
    b = tab[name + "_reassigned"]
    m = tab[name + "_reassigned_mix"]
    s = tab[name + "_symmetric"]
    np.testing.assert_allclose(b, np.mean([tab[name + f"_shift{r}"] for r in range(1, 4)]))
    v = b - m
    gap = (a / 4 + 3 * m / 4 - s) * 16 / 3
    assert gap > 0 and v >= -1e-7
    # In-sample risk of a mixture (1-w)*true + w*mean_of_derangements.
    raw = (a - m + gap) / (2 * gap)
    w = np.clip(raw, 0, 1)
    oracle = (1 - w) * a + w * m - w * (1 - w) * gap
    assert oracle <= min(a, m) + 1e-9
    return dict(
        source=source,
        examples=name,
        true=a,
        wrong=b,
        wrong_mix=m,
        symmetric=s,
        gain=b - a,
        mix_gain=m - a,
        dispersion=v,
        disagreement=gap,
        fitted_weight=w,
        fitted_score=oracle,
        projection=(a - m + gap) ** 2 / (4 * gap),
    )


def main():
    pair, layout = [], []
    for source in CASES:
        tables = {
            tag: check(source, tag)
            for tag in [
                "profiles",
                "budget_level",
                "budget_off",
                "forest",
                "weekday_base",
                "weekday_forest",
                "support_all",
                "support_prior",
                "pairing",
                "layout",
                "memory_all",
                "memory_prior",
                "signature",
            ]
        }
        p = tables["pairing"]
        for label in ["chronos2", "base", "large"]:
            rep = check(source, "repeat_" + label)
            for name in ("true", "wrong"):
                np.testing.assert_allclose(
                    rep[name], np.mean([rep[name + str(k)] for k in range(3)])
                )
            if label == "base":
                np.testing.assert_allclose(
                    [rep.average, rep.calendar], [p.all_past_mean, p.calendar], rtol=1e-6
                )
        for cohort in ["random", "matched"]:
            pair.append(pairing(source, cohort, p))
        z = tables["layout"]
        for name in ["unit", "date", "both", "random"]:
            a = z["single_" + name]
            m = z["combined_" + name]
            assert a >= m - 1e-7
            v = a - m
            diff = z.single_random - a
            change = z.combined_random - m
            np.testing.assert_allclose(
                diff, change + (z.single_random - z.combined_random) - v, atol=1e-12
            )
            layout.append(
                dict(
                    source=source,
                    grouping=name,
                    single=a,
                    combined=m,
                    dispersion=v,
                    gain=diff,
                    combined_gain=change,
                    dispersion_gain=diff - change,
                )
            )
        support = tables["support_all"]
        for name in ("calendar", "matched", "calendar_matched"):
            np.testing.assert_allclose(support[name], tables["signature"][name], rtol=1e-6)
        for name in ["random", "shuffle", "masked_random", "masked_shuffle"]:
            np.testing.assert_allclose(
                support[name], np.mean([support[f"{name}_{r}"] for r in range(1401, 1405)])
            )
        for name in ["mix", "raw", "residual"]:
            np.testing.assert_allclose(support["forest_" + name], tables["forest"][name], rtol=1e-8)
        np.testing.assert_allclose(support.masked_forest, tables["weekday_forest"].tree, rtol=1e-8)
        np.testing.assert_allclose(
            [support.calendar, tables["memory_all"].calendar], p.calendar, rtol=1e-6
        )
        if source != "seattle":
            old = pd.read_csv(DEST / (source + ".csv"))
            ref = old.loc[(old.model == "year_flag") & (old["sample"] == "holiday"), "crps"].iloc[0]
            # Independent bfloat16 runs differ in batch composition. Check reported precision.
            print("Continuous replay", source, tables["memory_all"].continuous - ref)
            assert round(tables["memory_all"].continuous, 3) == round(ref, 3)
    for key, rows in [("pairing_contrasts", pair), ("layout_contrasts", layout)]:
        tab = pd.DataFrame(rows)
        print(tab.round(4).to_string(index=False))
        tab.to_csv(DEST / (key + ".csv"), index=False)


if __name__ == "__main__":
    main()
