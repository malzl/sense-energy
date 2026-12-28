"""Cross-model comparisons on matched NHS days. No individual forecasts exported."""

import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "icml_spans"))
from data import LOCAL, load  # noqa: E402
from fit import predict  # noqa: E402
from sample import choose  # noqa: E402
from trajectory_metrics import bootstrap, evaluate, mix, nested, ranks, trajectories  # noqa: E402


def matched_donors(m, j):
    from nhs_source import date, valid, y

    test = pd.Timestamp("2025-06-01")
    offset = date.get_loc(test)
    raw_dates = m.day.to_numpy() + offset
    assert (date[raw_dates].dayofweek == m.week.to_numpy()).all()
    donors = np.zeros((len(m), 28), dtype=int)
    for iswknd in [False, True]:
        eligible = np.flatnonzero(valid[:, j] & ((date.dayofweek >= 5) == iswknd))
        ix = (m.week.to_numpy() >= 5) == iswknd
        i = np.searchsorted(eligible, raw_dates[ix] - 2, side="right")
        assert (i >= 28).all()
        donors[ix] = eligible[i[:, None] + np.arange(-28, 0)]
    assert np.all(donors <= raw_dates[:, None] - 2)
    return y[donors, j]


def main(subset):
    from nhs_source import GRID, assemble, cases, date, panel, r, valid, y

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    path = Path(os.environ["D"])
    if subset:
        _, _, sub = panel()
        sample = choose(sub)
        tag = "pathfm"
    else:
        tag = "dependence"
    start = time.monotonic()
    tx = load("nhs", "test", "x")
    test = pd.read_csv(LOCAL / "nhs/test/index.csv")
    pred = predict("nhs", "nested", 413, 100, tx)
    predictions = [pred]
    for seed in [103, 1709]:
        predictions.append(predict("nhs", "nested", seed, 100, tx))
    assert len(test) == len(pred) == 21240
    print(tag, "predicted", time.monotonic() - start, flush=True)
    logs = defaultdict(list)
    m_list = []
    for m, q, order, obs, _old, _scale, _hist in cases(False):
        j = int(m.j.iloc[0])
        ix = np.flatnonzero(test.j == j)
        assert np.array_equal(test.day.to_numpy()[ix], m.day.to_numpy())
        if subset:
            dates = sample.loc[sample.j == j, "slotday"].to_numpy()
            jj = np.searchsorted(m.day.to_numpy(), dates)
            assert np.array_equal(m.day.to_numpy()[jj], dates)
            m = m.iloc[jj].copy()
            q, order, obs, ix = q[jj], order[jj], obs[jj], ix[jj]
        m["cluster"] = pd.factorize(r.trust)[0][j]
        m_list.append(m)
        daily = assemble(q, order)
        levels = load("nhs", "test", "alt")[ix]
        np.testing.assert_allclose(daily, load("nhs", "test", "daily")[ix], atol=1.0e-6)
        np.testing.assert_allclose(obs, load("nhs", "test", "y")[ix], atol=1.0e-6)
        margins = np.sort(daily, axis=1)

        def aligned(paths, marg=margins):
            np.testing.assert_allclose(np.sort(paths, axis=1), marg, atol=1.0e-8)
            return trajectories(paths)

        e = trajectories(daily)
        level_ranks = aligned(levels)
        w = aligned(assemble(q, ranks(matched_donors(m, j))))
        ne = nested(pred[ix])
        norm = ndtri(GRID)[order]
        rng = np.random.default_rng(413 + j)
        z = norm @ rng.normal(size=(len(q), 28, 28))
        gauss = aligned(assemble(q, z.argsort(-1).argsort(-1)))
        methods = dict(
            whole_day=e,
            levels=level_ranks,
            weekday=w,
            weekday_half=mix(e, w),
            levels_half=mix(e, level_ranks),
            gaussian=gauss,
            nested=ne,
            nested_half=mix(e, ne),
        )
        if subset:
            native = np.load(path / "samples" / f"batch{20 * j:04d}.npy").astype("float64")
            mu = y[valid[:, j] & (date < "2025-06"), j].mean()
            pf = trajectories(np.maximum(native, 0) / mu)
            pr = aligned(assemble(q, ranks(native)))
            methods.update(
                pathfm=pf, pathfm_half=mix(e, pf), pathfm_ranks=pr, pathfm_ranks_half=mix(e, pr)
            )
        else:
            flat = np.broadcast_to(np.arange(28), order.shape)
            methods["independent"] = aligned(assemble(q, rng.permuted(flat, axis=-1)))
        for key, raw in methods.items():
            logs[key].append(pd.DataFrame(evaluate(raw, obs)))
        for mixed in (False, True):
            rows = []
            for pp in predictions:
                base = nested(pp[ix])
                rows.append(pd.DataFrame(evaluate(mix(e, base) if mixed else base, obs)))
            logs["nested_three_half" if mixed else "nested_three"].append(sum(rows) / 3)
        if j % 10 == 0:
            print(j, time.monotonic() - start, flush=True)
    all_m = pd.concat(m_list, ignore_index=True)
    aggregates = {k: pd.concat(rows, ignore_index=True) for k, rows in logs.items()}
    out = bootstrap(all_m, aggregates)
    out.to_csv(OUT / (tag + ".csv"), index=False)
    print(
        out.query('ref=="whole_day"')
        .pivot(index="method", columns="metric", values="mean")
        .round(6)
        .to_string()
    )
    print(tag, "done", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] == "pathfm")
