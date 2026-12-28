"""Observed four-hour gaps and simulated choices on the acute hospital subset.
Only aggregate results leave this script. Requires the restricted NHS archive.
"""

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, load
from fit import predict
from peak_spans import B, H, T, gap, recover
from score import SEEDS, summarize, wins
from timing_policy import hits


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    frame = pd.read_csv(LOCAL / "nhs/test/index.csv")
    meta = frame.loc[frame.acute].reset_index(drop=True)
    assert (len(meta), meta.j.nunique(), meta.cluster.nunique()) == (3043, 11, 7)

    def data(name):
        return load("nhs", "test", name)[frame.acute.to_numpy()]

    y = data("y")
    # The first slot is 00:00 to 00:30. Window indices run from 0 to 40.
    g = gap(y, 8)
    fixed = g[:, 16]
    best = g.max(1)
    outside = np.maximum(y[:, :16].max(1), y[:, 24:].max(1))
    np.testing.assert_array_equal(fixed, y.max(1) - outside)
    assert np.array_equal(fixed > 0, y[:, 16:24].max(1) > outside)

    def avg(a):
        return 100 * pd.Series(a).groupby(meta.j).mean().mean()

    rows = []
    for pct in np.arange(0, 20.01, 0.25):
        d = pct / 100
        morning = fixed >= d if d else fixed > 0
        any_start = best >= d if d else best > 0
        if d:
            mask = y > y.max(1, keepdims=True) - d
            length = T - mask.argmax(1) - mask[:, ::-1].argmax(1)
            assert np.array_equal(length <= 8, any_start)
            assert np.array_equal(~(mask[:, :16].any(1) | mask[:, 24:].any(1)), morning)
        rows.append(dict(target_pct=pct, morning=avg(morning), any_start=avg(any_start)))
    curves = pd.DataFrame(rows)
    curves.to_csv(OUT / "hospital_gaps.csv", index=False)
    print(curves.iloc[::20].round(4).to_string(index=False), flush=True)

    d = 0.1
    frac = np.minimum(g / d, 1)
    # Verify all 41 starts with an independent, literal intervention.
    for i in range(T - 7):
        after = y.copy()
        after[:, i : i + 8] = np.maximum(after[:, i : i + 8] - d, 0.0)
        np.testing.assert_allclose((y.max(1) - after.max(1)) / d, frac[:, i], atol=1.0e-11)

    def assess(v):
        return {
            name: 100 * wins(v, actual)
            for name, actual in [("positive", g > 0), ("full", g >= d), ("fraction", frac)]
        }

    x = data("x")
    timing = hits(data("daily"), 8)
    historical = np.load(LOCAL / "nhs/ranks.npz")["s8"][frame.acute.to_numpy(), :2].mean(1)
    restricted = np.where(
        np.isclose(timing, timing.max(1, keepdims=True), rtol=0, atol=1.0e-12), historical, -1.0
    )
    choices = {
        "morning": assess(np.broadcast_to(np.arange(T - 7) == 16, g.shape).astype(float)),
        "timing": assess(timing),
        "timing_value_ties": assess(restricted),
        "history": assess(historical),
        "hindsight": assess(frac),
    }
    for kind in ["nested", "value"]:
        draws = []
        for seed in SEEDS:
            z = predict("nhs", kind, seed, 100, x)
            v = (
                recover(z, 8)[:, 1]
                if kind == "nested"
                else z.reshape(-1, B, H, T)[:, 1, 7, : T - 7]
            )
            draws.append(assess(0.5 * (historical + v)))
        choices[kind + "_mix"] = {name: np.mean([s[name] for s in draws], 0) for name in draws[0]}
    stats = summarize(meta, choices)
    old = pd.read_csv(OUT / "nhs_nhs_100_413-103-1709_acute.csv")
    old = old.loc[(old.ref == "history") & (old.metric == "four")].set_index("method")
    table = stats[stats.ref == "history"].pivot(index="method", columns="metric", values="mean")
    for key in ["nested_mix", "value_mix", "history", "hindsight"]:
        np.testing.assert_allclose(
            table.loc[key, "fraction"], old.loc[key, "mean"], atol=1.0e-5, rtol=0.0
        )
    np.testing.assert_allclose(
        table.loc[["morning", "hindsight"], "full"], curves.loc[40, ["morning", "any_start"]]
    )
    print(table.round(5).to_string())
    stats.to_csv(OUT / "hospital_choices.csv", index=False)


if __name__ == "__main__":
    main()
