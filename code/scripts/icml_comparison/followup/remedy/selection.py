"""Chronological model selection, deployment preferences and exposure comparisons."""

import numpy as np
import pandas as pd
from cached import OUT, SOURCE, TABLE, comparison, get


def deployment():
    for src in SOURCE:
        root = f"future_{src}_tiny_718_issue"
        opts = {
            "fixed50": "_random_future",
            "fixed50new": "_future",
            "fixed90": "_random_future_early",
            "fixed10": "_random_future_late",
            "alternate": "_random_future_rotated",
            "alternatenew": "_future_rotated",
        }
        runs = {k: get(root + v) for k, v in opts.items()}
        ref = runs["fixed50"]
        for z in runs.values():
            for key in ("day", "train", "future_day", "future_group", "future_j", "future_cr_0"):
                np.testing.assert_array_equal(z[key], ref[key])
        d, g, j = [ref["future_" + key] for key in ("day", "group", "j")]
        cutoff = d.min() + (d.max() - d.min() + 1) // 4
        valid = d < cutoff - 1
        later = d >= cutoff
        for split in ("common", "separate"):
            # The common model minimises mean CRPS across tasks. Separate models
            # minimise each task in turn. Selection never uses scoring dates.
            def select(keys, valid=valid, later=later, runs=runs, split=split):
                candidates = [(key, e) for key in keys for e in (0, 4, 16, 64)]

                def scores(pair):
                    return runs[pair[0]][f"future_cr_{pair[1]}"]

                tasks = [slice(None)] if split == "common" else [0, 1]
                chosen = [min(candidates, key=lambda x: scores(x)[valid, t].mean()) for t in tasks]
                labels = " ".join(f"{run}:{e}" for run, e in chosen)
                return labels, np.column_stack(
                    [scores(x)[later, t] for x, t in zip(chosen, tasks, strict=True)]
                )

            for policy in ("all", "balanced"):
                fixed = (
                    ("fixed50", "fixed50new", "fixed90", "fixed10")
                    if policy == "all"
                    else ("fixed50", "fixed50new")
                )
                fixed_label, x = select(fixed)
                r, y = select(("alternate", "alternatenew"))
                yield from comparison(
                    g[later],
                    j[later],
                    d[later],
                    x,
                    y,
                    data=src,
                    model=split,
                    policy=policy,
                    baseline=fixed_label,
                    alternative=r,
                )


def dose():
    frame = pd.read_csv(TABLE / "modern.csv").query("share==70 and epoch>0")
    assert len(frame) == 30
    frame = frame[
        [
            "data",
            "model",
            "rate",
            "epoch",
            "distortion",
            "predicted_distortion",
            "withheld",
            "reused",
            "early",
            "midnight",
        ]
    ].copy()
    frame["pass"] = frame.epoch
    frame["rate_x_pass"] = frame.epoch * 10.0 ** (5 - frame.rate)
    frame["log_rate_x_pass"] = np.log1p(frame.rate_x_pass)
    frame["sqrt_pass"] = np.sqrt(frame.epoch)
    # Estimate one least-squares slope on the other panel. Force zero at no training.
    # These are descriptive predictions across repeated trajectories on the same panels.
    for model in ("both", "chronos2"):
        y = frame.copy() if model == "both" else frame.query("model=='chronos2'").copy()
        for src in SOURCE:
            train = y[y.data != src]
            test = y[y.data == src].copy()
            for name in ("pass", "rate_x_pass", "log_rate_x_pass", "sqrt_pass"):
                b = (train[name] @ train.distortion) / (train[name] @ train[name])
                test[name + "_pred"] = test[name] * b
            test["same_config_pred"] = test.merge(
                train, on=["model", "rate", "epoch"], suffixes=("", "_ref"), validate="one_to_one"
            ).distortion_ref.to_numpy()
            test["balanced_pred"] = test.predicted_distortion
            test["zero_pred"] = 0.0
            test["scope"] = model
            yield test


def results():
    z = pd.DataFrame(deployment())
    z.to_csv(OUT / "selection.csv", index=False)
    print(z.query("policy=='all'").round(2).to_string(index=False))
    dose_est = pd.concat(list(dose()))
    dose_est.to_csv(OUT / "exposure.csv", index=False)
    rows = []
    for group, d in dose_est.groupby("scope"):
        for key in d:
            if key.endswith("_pred"):
                e = d[key] - d.distortion
                rows.append(
                    dict(
                        scope=group,
                        method=key,
                        n=len(d),
                        mae=e.abs().mean(),
                        rmse=(e.pow(2).mean()) ** 0.5,
                        worst=e.abs().max(),
                    )
                )
    score = pd.DataFrame(rows)
    score.to_csv(OUT / "exposure_summary.csv", index=False)
    print(score.round(2).to_string(index=False))


if __name__ == "__main__":
    results()
