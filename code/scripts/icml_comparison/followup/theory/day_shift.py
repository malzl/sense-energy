"""Portugal calendar sensitivity, unchanged evaluation days and 24 training days per customer."""

import comparators as cmp
import numpy as np
import pandas as pd
import torch
from chronos.chronos_bolt import ChronosBoltModelForForecasting
from pilot import OUT, ROOT


def entries(always, n, rng):
    # Count and sample admissible sequences of n start dates, at least 51 days apart.
    after = np.searchsorted(always, always + 51)
    counts = np.zeros((n + 1, len(always) + 1))
    counts[0, :] = 1
    for k in range(1, n + 1):
        counts[k, :-1] = np.cumsum(counts[k - 1, after][::-1])[::-1]
    result = []
    start = 0
    assert counts[n, start] > 0
    for k in range(n, 0, -1):
        w = counts[k - 1, after[start:]]
        i = rng.choice(len(w), p=w / w.sum()) + start
        result.append(always[i])
        start = after[i]
    return np.array(result)[:, None] + np.arange(4)[None, :] * 14


def spread(allowed):
    with np.load(ROOT / "results/experiments/icml_comparison/overlap/uci.npz") as data:
        cutoff = (data["ends"][0] + 15) // 48
        series = data["x"]
        scales = data["scale"]
    ds = np.arange(cutoff - 365, cutoff - 8)
    days = []
    for j, x in enumerate(series):
        good = np.isfinite(x[ds[:, None] * 48 + np.arange(-351, 48)]).all(1)
        init = ds[:-42][good[:-42] & good[14:-28] & good[28:-14] & good[42:]]
        eligible = init[np.isin(init % 7, allowed)]
        days.append(entries(eligible, 6, np.random.default_rng([20261219, j])))
    d = np.array(days).reshape(len(series), -1)
    assert d.shape == (80, 24) and np.diff(d, axis=1).min() >= 9
    assert d.max() * 48 + 47 < cutoff * 48 - 351
    raw = series[np.arange(len(series))[:, None, None], d[:, :, None] * 48 + np.arange(-351, 48)]
    assert np.isfinite(raw).all()
    return raw.reshape(-1, 399), np.repeat(scales, 24), d.ravel()


def evaluate(net):
    train, test = cmp.pilot.sample("uci")
    pick = np.random.default_rng(20261219).permutation(len(test[0]))[:2048]
    test = tuple(v[pick] for v in test)
    old = np.unique(train[2] % 7)
    weekdays = np.isin(test[2] % 7, old)
    te = cmp.calibration.extract(net, test)
    xt = cmp.features(test, te)
    original = cmp.losses(te[1], te[2]).mean((1, 2))
    records = []
    for schedule, inputs in [
        ("observed", train),
        ("spread_four", spread(old)),
        ("spread_seven", spread(np.arange(7))),
    ]:
        print(schedule, len(np.unique(inputs[2])), np.bincount(inputs[2] % 7), flush=True)
        tr = cmp.calibration.extract(net, inputs)
        x = cmp.features(inputs, tr)
        y = -tr[1][:, :, :, 4]
        for seed in range(4):
            rng = np.random.default_rng([4326, seed])
            a = rng.random((len(train[0]) // 4, 4)).argsort(axis=1).ravel()
            for model in ["calendar", "state", "state_calendar", "history_calendar"]:
                for mode in ("target", "lead"):
                    c = cmp.corrections(x[model], y, xt[model], a, mode, 1.0)
                    score = cmp.losses(te[1] + c[:, :, :, None], te[2]).mean((1, 2))
                    for stratum, idx in [
                        ("all", np.ones(len(test[0]), bool)),
                        ("four", weekdays),
                        ("other", ~weekdays),
                    ]:
                        records.append(
                            dict(
                                schedule=schedule,
                                dates=len(np.unique(inputs[2])),
                                seed=seed,
                                model=model,
                                alignment=mode,
                                stratum=stratum,
                                n=int(idx.sum()),
                                original=original[idx].mean(),
                                adjusted=score[idx].mean(),
                            )
                        )
        pd.DataFrame(records).to_csv(OUT / "shift.csv", index=False)
    return pd.DataFrame(records)


def summary(df):
    g = ["schedule", "dates", "model", "stratum", "n"]
    result = (
        df.groupby(g)
        .original.mean()
        .to_frame()
        .join(df.groupby(g + ["alignment"]).adjusted.mean().unstack())
    )
    result["gain"] = 100 * (1 - result.target / result.original)
    result.to_csv(OUT / "shift_summary.csv")
    print(result.round(3).to_string())
    agg = pd.read_csv(OUT / "comparator_summary.csv").query(
        "data=='uci' and mix=='balanced' and reg==1 and model!='history' and window=='full'"
    )
    comparison = agg.merge(
        result.reset_index().query("schedule=='observed' and stratum=='all'"), on="model"
    )
    for c in ["lead", "target"]:
        np.testing.assert_allclose(comparison[c + "_x"], comparison[c + "_y"], rtol=1.0e-6)


if __name__ == "__main__":
    torch.set_num_threads(3)
    net = ChronosBoltModelForForecasting.from_pretrained(
        "/tmp/sense-icml27-bolt", local_files_only=True
    ).eval()
    summary(evaluate(net))
