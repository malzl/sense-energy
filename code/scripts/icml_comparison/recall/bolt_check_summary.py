"""Verify the two auxiliary experiments and write their aggregate results. No fitting."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/recall"
PAPER = ROOT / "results/papers/icml_forecast_audit"


def results(src, mode):
    path = OUT / f"bolt_{src}_{mode}_scores.csv"
    scores = pd.read_csv(path).set_index("setting")
    folds = pd.read_csv(path.with_name(path.name.replace("scores", "folds")))
    n = {"sense": 993, "uci": 1200}[src]
    assert folds.fold.to_list() == [1, 2, 3, 4, 5]
    assert folds.n_test.sum() == n and (folds.n_test + folds.n_train + folds.n_val == n).all()
    assert (folds.share - 0.70).abs().max() < 0.01
    if mode == "stop":
        assert folds.n_val.sum() == n and np.array_equal(folds.n_val, np.roll(folds.n_test, -1))
        assert set(scores.index) == {"selected", "matched16"}
        assert folds.epoch.between(1, 16).all()
    else:
        assert folds.n_val.sum() == 0 and list(scores.index) == ["default"]
        for fold in folds.itertuples():
            seed = 839 + fold.fold
            with np.load(OUT / f"grid_{src}_tiny_{seed}_70.npz") as grid:
                train = grid["train"]
                assert train.sum() == fold.n_train
                assigned = (grid["bit"][train, None] == [0, 1]) | ~grid["tagged"][train, None]
            draws = np.random.default_rng([seed, 4977]).integers(assigned.size, size=32000)
            np.testing.assert_allclose(assigned.flatten()[draws].mean(), fold.share, atol=1e-7)
    for k in ("reused", "withheld", "gap", "mean"):
        assert (scores[k + "_lo"] <= scores[k]).all() and (scores[k + "_hi"] >= scores[k]).all()
    np.testing.assert_allclose(
        scores.reused, 100 * (scores.train_a - scores.train_b) / scores.train_a
    )
    np.testing.assert_allclose(
        scores.withheld, 100 * (scores.held_a - scores.held_b) / scores.held_a
    )
    np.testing.assert_allclose(scores.gap, scores.withheld - scores.reused)
    np.testing.assert_allclose(scores["mean"], (scores.held_a + scores.held_b) / 2)
    return scores, folds


def format_result(name, row):
    def interval(k):
        return f"{row[k]:.1f} [{row[k + '_lo']:.1f}, {row[k + '_hi']:.1f}]"

    return f"| {name} | {interval('reused')} | {interval('withheld')} | {interval('gap')} | {row['mean']:.2f} |"


def table(data):
    lines = [
        "| Dataset and fit | Training (%) | Held out (%) | Gap (points) | Held out CRPS |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in data:
        lines.append(format_result(name, row))
    return "\n".join(lines)


def main():
    stops, defaults, epochs, shares = [], [], [], []
    for src, name in (("sense", "SENSE"), ("uci", "Portugal")):
        scores, folds = results(src, "stop")
        epochs.append(", ".join(str(int(v)) for v in folds.epoch))
        stops.extend(
            [
                (name + ", validation", scores.loc["selected"]),
                (name + ", epoch 16", scores.loc["matched16"]),
            ]
        )
        scores, folds = results(src, "default")
        shares.extend(folds.share)
        defaults.append((name, scores.loc["default"]))
    text = f"""# Chronos-Bolt Tiny at two issue times

These two checks are separate from the manuscript. They use the existing 993 SENSE pairs and 1,200 Portuguese pairs. Both compare forecasts at 16:30 and midnight of the same 48 half hours. About 70% of training forecasts use 16:30.

A positive percentage means that the midnight forecast reduced the continuous ranked probability score (CRPS). The gap equals the percentage reduction on dates held out minus that on training dates. The last column gives the mean scaled CRPS at the two issue times on dates held out. The 95% intervals use 3,999 common draws of weights for trusts or customers and 14-day periods. They condition on the fitted models and the selected checkpoints. They do not measure variation across training runs.

## Choosing the epoch on separate dates

{table(stops)}

Each fit used three of the original five groups for training. We used the next group after the test group, in cyclic order, for validation. Across the five fits we averaged three training scores for each pair and compared them with its single test score. We excluded validation scores from both sides of the comparison. The rule selected the lowest validation CRPS averaged across issue times, with the first minimum preferred. It stopped after two epochs without improvement or at epoch 16. The selected epochs in fold order were {epochs[0]} for SENSE and {epochs[1]} for Portugal.

We continued each fit to epoch 16 to measure the difference on the same training trajectory. Both checkpoints used the original learning rate of 0.0001, fixed inputs, 64 pairs per batch and the original scaled quantile loss. The matched epoch 16 estimates differ from Figure 4c because fewer pairs entered each fit.

In SENSE, both estimates favoured midnight at the selected epochs. In Portugal the estimate on training dates was close to zero and its interval included both signs. The point estimates gave the same ranking after selection in both datasets, although the gap in Portugal remained positive. The average of the two scores on dates held out was lower at the selected checkpoints in both datasets.

## Using the documented training schedule

{table(defaults)}

With this schedule the point estimates favoured midnight in both evaluations, although the interval on training dates in Portugal included zero. In both datasets training dates understated the benefit of the extra observations. The gap was 2.7 points in SENSE and 5.1 points in Portugal. Both intervals for the gap excluded zero.

We used the [AutoGluon fine-tuning settings for Chronos-Bolt](https://auto.gluon.ai/dev/_modules/autogluon/timeseries/models/chronos/model.html) for the initial learning rate (0.00001), linear decay, no warm-up, AdamW, 1,000 updates and 32 examples per update. We retained the original groups and assigned issue times for each pair. The training sample comprised four groups and the test sample one. We drew 32,000 assigned records with replacement per fit. The realised share of early forecasts ranged from {min(shares) * 100:.2f}% to {max(shares) * 100:.2f}%.

The model used 336 or 351 readings, with the same 48 targets at leads 16–63 or 1–48. We used single precision and masked unused target positions before computing the quantile loss. We checked the masked loss against the native loss on the first batch of each fit. This comparison uses the documented optimiser and schedule within the experiment. A standard AutoGluon run on continuous series would also choose forecast origins. Several training choices differ from the original experiment, so these results do not isolate the learning rate.

## Reproduction

From the repository root, the two modes of the script are `--mode stop` and `--mode default`. Each accepts `--source sense` or `--source uci`. A new run requires the original data and assignments. To check the saved aggregates without new fits, run `python code/scripts/icml_comparison/recall/bolt_check_summary.py`.

The [training script](../../../code/scripts/icml_comparison/recall/bolt_checks.py) reads the original five groups and assignments. The [summary script](../../../code/scripts/icml_comparison/recall/bolt_check_summary.py) verifies the sample counts, realised shares and score calculations. The local [aggregate results](../../experiments/icml_comparison/recall/) have names that start with bolt_sense or bolt_uci. No weights, individual scores or forecasts were saved for these checks.
"""
    (PAPER / "BOLT_CHECKS.md").write_text(text)
    print(table(stops))
    print(table(defaults))


if __name__ == "__main__":
    main()
