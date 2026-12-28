"""Reselect the checkpoint inside every draw and report variation over the three MLP seeds."""

import numpy as np
import pandas as pd
from cached import OUT, SOURCE, get, reduction, weight


def resampled_selection():
    original = pd.read_csv(OUT / "selection.csv")
    opts = {
        "fixed50": "_random_future",
        "fixed50new": "_future",
        "fixed90": "_random_future_early",
        "fixed10": "_random_future_late",
        "alternate": "_random_future_rotated",
        "alternatenew": "_future_rotated",
    }
    for src in SOURCE:
        root = f"future_{src}_tiny_718_issue"
        ref = get(root + opts["fixed50"])
        days = ref["future_day"]
        groups = ref["future_group"]
        cutoff = days.min() + (days.max() - days.min() + 1) // 4
        scores = []
        labels = []
        for name, suffix in opts.items():
            z = get(root + suffix)
            np.testing.assert_array_equal(days, z["future_day"])
            for e in (0, 4, 16, 64):
                scores.append(z[f"future_cr_{e}"])
                labels.append(name)
        values = np.stack(scores, axis=1)
        for block in (14, 28):
            split = days >= cutoff
            a = values.reshape(len(days), -1)
            w = np.concatenate([a * ((days < cutoff - 1)[:, None]), a * split[:, None]], axis=1)
            samples = np.vstack([w.sum(axis=0), weight(groups, days, w, block)])
            draws = samples.reshape(len(samples), 2, len(scores), 2)
            for policy in ("all", "balanced"):
                fixed = (
                    ("fixed50", "fixed50new", "fixed90", "fixed10")
                    if policy == "all"
                    else ("fixed50", "fixed50new")
                )
                for model in ("common", "separate"):

                    def estimate(names, draws=draws, labels=labels, model=model):
                        xs = draws[:, :, np.isin(labels, names)]
                        validation = xs[:, 0]
                        if model == "common":
                            validation = validation.mean(axis=2, keepdims=True)
                        idx = np.argmin(validation, axis=1)[:, None, :]
                        return np.take_along_axis(xs[:, 1], idx, axis=1)[:, 0]

                    x, y = estimate(fixed), estimate(("alternate", "alternatenew"))
                    row = original.query(
                        "data==@src and policy==@policy and model==@model"
                    ).set_index("task")
                    for task, t in (("average", slice(None)), ("first", 0), ("second", 1)):
                        e = reduction(
                            x[:, t].reshape(len(draws), -1).mean(1),
                            y[:, t].reshape(len(draws), -1).mean(1),
                        )
                        np.testing.assert_allclose(e[0], row.loc[task, "reduction"])
                        lo, hi = np.percentile(e[1:], (2.5, 97.5))
                        yield dict(
                            data=src,
                            model=model,
                            policy=policy,
                            block=block,
                            task=task,
                            reduction=e[0],
                            lo=lo,
                            hi=hi,
                            conditional_lo=row.loc[task, f"lo{block}"],
                            conditional_hi=row.loc[task, f"hi{block}"],
                        )


def mlp():
    x = pd.read_csv(OUT / "mlp.csv")
    assert len(x) == 108
    for src in SOURCE + ("noaa",):
        rows = x.query("data==@src")
        for epoch in (4, 16, 64, "selected"):
            if epoch == "selected":
                y = rows.query("picked")
                assert len(y) == 12
                value = "evaluation"
            else:
                y = rows[rows.epoch == epoch]
                value = "later"
            z = y.pivot(index="seed", columns="regime", values=value)
            for regime in ("alternating", "redraw", "blocks"):
                gains = reduction(z.fixed, z[regime])
                a, b = z.fixed.mean(), z[regime].mean()
                yield dict(
                    data=src,
                    epoch=epoch,
                    regime=regime,
                    initial=a,
                    changed=b,
                    reduction=reduction(a, b),
                    seed_lo=gains.min(),
                    seed_hi=gains.max(),
                    wins=(gains > 0).sum(),
                )


if __name__ == "__main__":
    d = pd.DataFrame(resampled_selection())
    print(d.query("task=='average' and block==14").round(2).to_string(index=False))
    d.to_csv(OUT / "selection_draws.csv", index=False)
    m = pd.DataFrame(mlp())
    print(m.query("epoch=='selected'").round(2).to_string(index=False))
    m.to_csv(OUT / "mlp_summary.csv", index=False)
