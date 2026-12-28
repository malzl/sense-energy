"""Fixed training schedules and retrospective bounds for electricity imports.

Run `python -B dispatch.py` for the data-free checks. Supply `electricity` for the
public panel or `nhs` for the restricted panel after the three full-data fits and
budget comparisons. No raw cases, fitted schedules or identifiers are written.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from budget import (
    LOCAL,
    OUT,
    POWER,
    SEEDS,
    TOL,
    WIDTH,
    T,
    average,
    best,
    evaluate,
    load,
    mixture,
    model_values,
    reductions,
)
from peak_spans import gap

# With y already divided by the historical mean, the energy available is
# 0.4 mean-power hours or 0.8 units summed over half-hours.
DT = 0.5
ENERGY = 0.4
assert T == 48 and WIDTH == (4, 8)
assert all(np.isclose(d * k * DT / 100, ENERGY) for k, d in zip(WIDTH, POWER, strict=True))


def threshold(y, power):
    """Least attainable peak given the entire profile. No recharge or losses.

    For a ceiling h to be attainable, all positive excesses y-h must fit the
    power limit. Their sum times DT must fit the energy budget. The excess sum
    is the largest prefix sum of the sorted readings minus prefix length times
    h, including a zero-length prefix. The bounds below are jointly attainable.
    """
    top = np.sort(y, axis=1)[:, ::-1]
    peak = top[:, 0]
    k = np.arange(1, y.shape[1] + 1)
    energy_floor = ((top.cumsum(1) - ENERGY / DT) / k).max(1)
    ceiling = np.maximum(0, np.maximum(peak - power, energy_floor))
    draw = np.maximum(y - ceiling[:, None], 0)
    assert (draw <= power + 1e-10).all() and (DT * draw.sum(1) <= ENERGY + 1e-10).all()
    np.testing.assert_allclose((y - draw).max(1), ceiling, atol=1e-10)

    # Independent check of optimality by a bisection search on every day.
    lo, hi = np.zeros_like(peak), peak.copy()
    for _ in range(50):
        h = (lo + hi) / 2
        feasible = ((peak - h) <= power) & (DT * np.maximum(y - h[:, None], 0).sum(1) <= ENERGY)
        lo, hi = np.where(feasible, lo, h), np.where(feasible, h, hi)
    np.testing.assert_allclose(ceiling, hi, atol=1e-10, rtol=0)
    return 100 * (peak - ceiling)


def uniform(y):
    """Best single block at any half-hour duration with power at most 0.20.

    Shorter blocks than two hours can be extended to two hours at the same
    power. Longer ones specify the same nominal energy. Clipping is at zero.
    """
    # For a full-day block there is no outside reading.
    out = np.minimum(y.max(1), ENERGY / (DT * T))
    for k in range(WIDTH[0], T):
        out = np.maximum(out, np.minimum(gap(y, k).max(1), ENERGY / (DT * k)))
    return 100 * out


def checks():
    # Exhaustively evaluate all starts and all half-hour durations including
    # durations shorter than two hours on artificial profiles.
    y = np.random.default_rng(42).random((64, T))
    y[:4] = 0
    y[1, 0] = 1
    y[2, [0, -1]] = 1
    y[3] = 1
    bound = threshold(y, 0.20)
    one = uniform(y)
    np.testing.assert_allclose(bound[:4], [0, 20, 20, 80 / T], atol=1e-10)
    np.testing.assert_allclose(one[:4], [0, 20, 80 / T, 80 / T], atol=1e-10)
    observed = np.zeros(len(y))
    for k in range(1, T + 1):
        for start in range(T - k + 1):
            after = y.copy()
            part = after[:, start : start + k]
            part[:] = np.maximum(0, part - min(0.20, ENERGY / (DT * k)))
            observed = np.maximum(observed, y.max(1) - after.max(1))
    np.testing.assert_allclose(one, 100 * observed, atol=1e-10, rtol=0)
    assert (bound >= one - 1e-9).all()
    print("Checked all single blocks and threshold dispatch on 64 synthetic profiles.")


def choose(pred, truth):
    """Apply the original tie rule and average over starts with equal values."""
    res = evaluate(pred, truth)
    return {
        "two": res["two_0"],
        "four": res["four_0"],
        "either": res["joint_0"],
        "four_use": res["four_use"],
        "four_full": 100 * best(pred[1], truth[1] >= 10)[1],
    }


def fixed(domain, test_sites):
    # Training y uses the historical mean available for the training period.
    # Testing uses the corresponding mean available before the test period.
    # The start and duration are frozen. Power stays at the same fraction
    # of the historical mean. Only site identifiers link the two periods.
    train = pd.read_csv(LOCAL / domain / "train/index.csv")
    fits = []
    for z in reductions(load(domain, "train", "y")):
        scores = pd.DataFrame(z).groupby(train.j).mean()
        assert test_sites.isin(scores.index).all()
        fits.append(scores.loc[test_sites].to_numpy())
    if domain == "nhs":
        assert (len(train), train.j.nunique()) == (23640, 77)
        # Each objective gives a unique, strictly positive maximiser here.
        for scores in [*fits, np.column_stack(fits)]:
            mx = scores.max(1, keepdims=True)
            assert (mx > TOL).all() and ((scores >= mx - TOL).sum(1) == 1).all()
    return fits


def paired(meta, outcomes, sample):
    """Equal weight per site, conditional on training, as in Appendix D."""
    ids, j = np.unique(meta.j.to_numpy(), return_inverse=True)
    b = pd.factorize(meta.b, sort=True)[0]
    c = pd.factorize(meta.groupby("j").cluster.first().reindex(ids))[0]
    shape = (b.max() + 1, len(ids))

    def matrix(v):
        return np.bincount(b * len(ids) + j, weights=v, minlength=np.prod(shape)).reshape(shape)

    n = matrix(np.ones(len(j)))
    dates = np.random.default_rng(413).exponential(size=(3999, len(n)))
    groups = np.random.default_rng(1324).exponential(size=(len(dates), c.max() + 1))[:, c]
    weights = (groups / groups.sum(1, keepdims=True)) / (dates @ n)

    def estimate(a):
        return (a.sum(0) / n.sum(0)).mean()

    rows = []
    for method, metrics in outcomes.items():
        for setting, data in metrics.items():
            a = matrix(data)
            refs = ["site_fixed"]
            if method == "nested_mix":
                refs += ["history", "value_mix", "separate_mix"]
            if method in ("threshold", "any_uniform"):
                refs += ["hindsight"]
            if method == "threshold" and setting == "either":
                refs += ["any_uniform"]
            if method == "site_fixed" and setting.startswith("four"):
                refs = ["morning"]
            for ref in refs:
                if method == ref:
                    continue
                z = matrix(outcomes[ref][setting])
                delta = a - z
                draws = ((dates @ delta) * weights).sum(1)
                low, high = np.quantile(draws, [0.025, 0.975])
                units = {"four_use": "pct_power", "four_full": "pct_days"}
                rows.append(
                    dict(
                        sample=sample,
                        setting=setting,
                        units=units.get(setting, "pct_mean"),
                        method=method,
                        reference=ref,
                        mean=estimate(a),
                        ref_mean=estimate(z),
                        difference=estimate(delta),
                        low=low,
                        high=high,
                        N=len(meta),
                        series=len(ids),
                        clusters=c.max() + 1,
                        blocks=len(n),
                    )
                )
    return pd.DataFrame(rows)


def verify(table, domain, sample):
    """Match existing evaluations, including the paired intervals for the joint choice."""
    old = pd.read_csv(OUT / f"{domain}_budget_{sample}.csv").set_index(["method", "metric"])
    for row in table.itertuples():
        if row.method not in old.index.levels[0] or row.setting == "four_full":
            continue
        key = {"two": "two_0", "four": "four_0", "either": "joint_0", "four_use": "four_use"}[
            row.setting
        ]
        # The fixed 08:00 schedule is compulsory even when the predicted
        # gain is zero. Its reference is therefore four_use scaled by 0.1.
        if row.method == "morning" and row.setting == "four":
            previous = old.loc[(row.method, "four_use"), "mean"] / 10
        else:
            previous = old.loc[(row.method, key), "mean"]
        np.testing.assert_allclose(row.mean, previous, atol=1e-6, rtol=0)
        if key == "joint_0" and row.method == "nested_mix" and row.reference != "site_fixed":
            prev = old.loc[(row.reference, key)]
            np.testing.assert_allclose(
                [row.difference, row.low, row.high],
                [prev.difference, prev.low, prev.high],
                atol=1e-6,
                rtol=0,
            )
    if sample == "acute":
        old = pd.read_csv(OUT / "hospital_choices.csv").set_index(["method", "metric", "ref"])
        for row in table.query("setting == 'four_full' and reference == 'site_fixed'").itertuples():
            if row.method in old.index.levels[0]:
                np.testing.assert_allclose(
                    row.mean, old.loc[(row.method, "full", "history"), "mean"], atol=1e-6, rtol=0
                )


def run(domain):
    meta = pd.read_csv(LOCAL / domain / "test/index.csv")
    trained = fixed(domain, meta.j)
    y = load(domain, "test", "y")
    truth = reductions(y)
    history = reductions(load(domain, "test", "daily"))
    scores = {
        "site_fixed": choose(trained, truth),
        "history": choose(history, truth),
        "hindsight": choose(truth, truth),
        "morning": {
            "four": truth[1][:, 16],
            "four_use": 10 * truth[1][:, 16],
            "four_full": 100 * (truth[1][:, 16] >= 10),
        },
    }
    x = load(domain, "test", "x")
    for kind in ("nested", "separate", "value"):
        scores[kind + "_mix"] = average(
            [choose(mixture(model_values(domain, kind, seed, x), history), truth) for seed in SEEDS]
        )

    # Compare identical daily energy budgets. For the two-hour and either
    # menus power is bounded by 0.2, and for four hours alone by 0.1.
    high = threshold(y, 0.20)
    scores["threshold"] = {"two": high, "four": threshold(y, 0.10), "either": high}
    scores["any_uniform"] = {"either": uniform(y)}
    assert (scores["any_uniform"]["either"] >= scores["hindsight"]["either"] - 1e-9).all()
    assert (high >= scores["any_uniform"]["either"] - 1e-9).all()
    for label, amount in scores["threshold"].items():
        assert (amount >= scores["hindsight"][label] - 1e-9).all()

    samples = {"full": np.ones(len(meta), bool)}
    if domain == "nhs":
        samples["acute"] = meta.acute.to_numpy()
        assert (len(meta), len(meta.j.unique()), samples["acute"].sum()) == (21240, 77, 3043)
    tables = []
    for sample, mask in samples.items():
        outcomes = {m: {k: v[mask] for k, v in items.items()} for m, items in scores.items()}
        table = paired(meta.loc[mask], outcomes, sample)
        verify(table, domain, sample)
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(OUT / f"dispatch_{domain}.csv", index=False)
    short = combined.query(
        "(setting in ['either','four_use','four_full'] and method == 'nested_mix' "
        "and reference == 'site_fixed') or (method == 'threshold' and reference == 'hindsight') "
        "or (method == 'any_uniform' and reference == 'hindsight')"
    )
    print(domain, short.iloc[:, :10].round(5).to_string(index=False), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="*", metavar="DOMAIN")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    checks()
    for domain in args.domains:
        if domain not in ("nhs", "electricity"):
            parser.error("Choose nhs or electricity.")
        run(domain)
