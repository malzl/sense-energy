"""Reanalyse the public wind scores with Python 3 and NumPy. No inference."""

import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MODELS = ("TimesFM 2.5", "TimesFM 3", "Chronos-2", "Chronos-3 Base", "Timestral-209M")
FIRST, SECOND = MODELS[:2]
FACTORS = (1, 2, 3, 4)
METRICS = ("crps_sum", "mae_sum", "lower_sum", "upper_sum")


def rows(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def load():
    # Columns 1 to 4 denote positions per observed half hour.
    # Original uses three actual ten-minute observations instead of copies.
    scores = {(model, col): np.full((10, 4), np.nan)
              for model in MODELS for col in (*FACTORS, "Original")}
    count = np.zeros(10, dtype=int)
    for row in rows("wind_windows.csv"):
        i = int(row["window"]) - 1
        n = int(row["targets"])
        assert 0 <= i < 10 and n > 0 and count[i] in (0, n)
        count[i] = n
        r = int(row["factor"])
        if row["variant"] == "Original":
            assert r == 3
            r = "Original"
        else:
            assert row["variant"] == ("Direct" if r == 1 else "Repeated")
        dest = scores[row["model"], r]
        assert np.isnan(dest[i, 0])
        dest[i] = [float(row[k]) if row[k] else np.nan for k in METRICS]
        score, error, low, high = dest[i]
        if r in (2, 4) and row["model"] in (FIRST, SECOND):
            assert np.isnan(dest[i, 1:]).all()
        else:
            assert 0 <= low <= score <= high and error >= 0
    assert count.sum() == 127933
    assert all(np.isfinite(v[:, 0]).all() for v in scores.values())
    return scores, count


def reduction(a, b, weights):
    """Paired percentage reduction relative to b. Inputs are sums, not means."""
    estimate = 100 * (1 - a.sum() / b.sum())
    draws = 100 * (1 - (weights @ a) / (weights @ b))
    low, high = np.quantile(draws, (0.025, 0.975))
    return f"{estimate:.2f}% [{low:.2f}, {high:.2f}]"


def compare(scores, n):
    total = n.sum()
    print("Mean CRPS (kW) for the same", total, "turbine half hours")
    print("Model                 1         2         3         4  Original")
    means = {k: v.sum(axis=0) / total for k, v in scores.items()}
    for model in MODELS:
        print(f"{model:15}", "".join(f"{means[model, r][0]:10.2f}" for r in (*FACTORS, "Original")))
    print("\nModel ranking by CRPS, lowest first")
    for r in FACTORS:
        order = sorted(MODELS, key=lambda model: means[model, r][0])
        print(r, " < ".join(order))
    print("\nTimesFM forecasts (kW)            CRPS       MAE     Lower     Upper")
    for model in (FIRST, SECOND):
        for r, label in [(1, "Direct"), (3, "Repeated"), ("Original", "Original")]:
            print(f"{model:13} {label:13}", "".join(f"{x:10.2f}" for x in means[model, r]))
        direct, repeated, original = [means[model, r][0] for r in (1, 3, "Original")]
        print(f"  Additional detail: {repeated-original:.2f} kW "
              f"({100*(repeated-original)/direct:.2f} percentage points of Direct)")

    # A single exponential weight per four-day block, shared by all forecasts.
    weights = np.random.default_rng(10863).exponential(size=(9999, 5)).repeat(2, axis=1)
    print("\nCRPS reduction [central 95% interval]. Negative values mean higher error.")
    for model in MODELS:
        a, b = scores[model, 3][:, 0], scores[model, 1][:, 0]
        print(f"{model} Repeated vs Direct: {reduction(a, b, weights)}")
    for r, label in [(1, "Direct"), (3, "Repeated")]:
        a, b = scores[FIRST, r][:, 0], scores[SECOND, r][:, 0]
        print(f"{label}, {FIRST} vs {SECOND}: {reduction(a, b, weights)}")
    print("\nConservative CRPS reduction for TimesFM 2.5 with Repeated")
    upper = scores[FIRST, 3][:, 3]
    for model in MODELS[1:]:
        lower = scores[model, 3][:, 2]
        print(f"vs {model}: {upper.sum()/total:.2f} vs {lower.sum()/total:.2f} kW, "
              f"{reduction(upper, lower, weights)}, {sum(upper < lower)}/10 windows")
    print("The bounds separate from all competitors:",
          all(upper.sum() < scores[m, 3][:, 2].sum() for m in MODELS[1:]))


def turbine_check(scores, n):
    t = np.array([[float(x) for x in row.values()] for row in rows("wind_turbines.csv")])
    assert t.shape == (134, 5) and t[:, 0].sum() == n.sum()
    print("\nTimesFM 2.5 minus TimesFM 3, averaged equally over turbines")
    for i, (r, label) in enumerate([(1, "Direct"), (3, "Repeated"), ("Original", "Original"),
                                     (3, "Repeated, upper minus lower")], 1):
        a, b = (3, 2) if i == 4 else (0, 0)
        gap = scores[FIRST, r][:, a] - scores[SECOND, r][:, b]
        np.testing.assert_allclose(t[:, i].sum(), gap.sum(), rtol=1e-10)
        print(f"{label}: {(t[:, i]/t[:, 0]).mean():.2f} kW, "
              f"negative for {sum(t[:, i] < 0)}/134 turbines and {sum(gap < 0)}/10 windows")


def select(scores, n):
    # Original uses extra measurements and is excluded from all candidate sets.
    losses = {k: a[:, 0] for k, a in scores.items() if k[1] in FACTORS}

    def choose(candidates):
        return min(candidates, key=lambda k: losses[k][:5].sum())

    def evaluate(key):
        return losses[key][5:].sum() / n[5:].sum()

    print(f"\nSelection on windows 1–5. Evaluation on windows 6–10 ({n[5:].sum()} targets).")
    for label, keys in [("Direct only", [k for k in losses if k[1] == 1]), ("All factors", losses)]:
        key = choose(keys)
        print(f"{label}: {key[0]}, factor {key[1]}, {evaluate(key):.2f} kW")
    for model in MODELS:
        key = choose(k for k in losses if k[0] == model)
        print(f"{model}, factor {key[1]}: {evaluate(key):.2f} kW "
              f"vs Direct {evaluate((model, 1)):.2f} kW")


if __name__ == "__main__":
    scores, n = load()
    compare(scores, n)
    turbine_check(scores, n)
    select(scores, n)

    filled = list(rows('wind_fill.csv'))
    for name in ['timesfm-2.5', 'timesfm-3']:
        subset = sorted([x for x in filled if x['model'] == name], key=lambda x: int(x['window']))
        assert [int(x['window']) for x in subset] == list(range(10))
        np.testing.assert_array_equal([int(x['n']) for x in subset], n)
        alt = sum(float(x['crps_sum']) for x in subset) / sum(n)
        print(f'{name} Original with gaps filled by the recorded means, CRPS {alt:.2f} kW')
