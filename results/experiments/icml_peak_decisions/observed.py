"""Observed near-peak span length and gap CRPS. No actions in these targets."""

import numpy as np
import pandas as pd
import torch
from compare import assemble, cases, gap, report, sample_crps
from spans import OUT, STEP, B, H, T, load_data, log, recover, soft_targets
from substitution import fit_once


def survival(g):
    return np.clip(g[:, None, :] / STEP - np.arange(4)[None, :, None], 0, 1)


def duration(p):
    # Positive probability on overflow is implicit. Last bin = any duration > six hours.
    return p[:, :, :-1].reshape(-1, B, H, T).sum(3).cumsum(2)


def daily(p):
    cumulative = recover(p, 8)
    return np.diff(cumulative * np.arange(1, 5)[None, :, None], axis=1, prepend=0)


def scores(pred, truth, g):
    # Exact expected CRPS for duration in hours, averaging over a uniform near-peak margin
    # inside each band. For the gap, survival is constant on each of four intervals.
    f = duration(pred)
    a = duration(truth)
    b = 0.5 * (f**2 - 2 * f * a + a).sum(2)
    s = daily(pred)
    assert np.diff(s, axis=1).max() < 2.0e-6
    o = survival(g)
    v = 100 * STEP * (s**2 - 2 * s * o + o).sum(1).mean(1)
    return dict(duration_first=b[:, 0], duration_average=b.mean(1), gap_binned=v)


def evaluate(predict):
    from collections import defaultdict

    tables = defaultdict(list)
    meta = []
    for m, q, order, obs, old, _scale, _hist in cases(False):
        meta.append(m)
        err = assemble(q, order)
        levels = assemble(q, old.transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1))
        from spans import features

        nn = predict(torch.from_numpy(features(q, old, err, m)))
        g = gap(obs, 8)
        actual = soft_targets(obs)

        def compress(paths, m=m):
            return (
                np.concatenate([soft_targets(z) for z in np.array_split(paths.reshape(-1, 48), 10)])
                .reshape(len(m), 28, B, -1)
                .mean(1)
            )

        pe = compress(err)
        pl = compress(levels)
        v = {
            "whole_day": pe,
            "levels": pl,
            "levels_half": 0.5 * (pe + pl),
            "nested": nn,
            "nested_half": 0.5 * (nn + pe),
        }
        for name, xx in v.items():
            raw = scores(xx, actual, g)
            tables[name].append(pd.DataFrame(raw))
        # Also compare unrounded gap scores of 28 and 56 trajectories.
        ge = np.minimum(gap(err, 8), 0.2)
        gl = np.minimum(gap(levels, 8), 0.2)
        for label, paths in [
            ("empirical", ge),
            ("levels_empirical", gl),
            ("blend_empirical", np.concatenate([ge, gl], axis=1)),
        ]:
            tables[label].append(
                pd.DataFrame(dict(gap_binned=100 * sample_crps(paths, np.minimum(g, 0.2)).mean(1)))
            )
    g = pd.concat(meta, ignore_index=True)
    a = {
        name: pd.concat(parts, ignore_index=True).to_dict("series")
        for name, parts in tables.items()
    }
    out = report(g, a, ["whole_day", "levels_half", "empirical", "blend_empirical"])
    log(
        out.query('ref=="whole_day" & group=="all"')
        .pivot(index="method", columns="metric", values="mean")
        .round(5)
        .to_string()
    )
    return out


if __name__ == "__main__":
    torch.set_num_threads(3)
    x, y, dev, _ = load_data(True)
    predict = fit_once(x, y, 413)
    out = evaluate(predict)
    out.to_csv(OUT / "observed_scores.csv", index=False)
    log("finished")
