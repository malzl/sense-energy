"""Use one set of turbines for forecasts and another for matching days."""

import numpy as np
import pandas as pd

from dates import BASE, DEST, GROUPS, load, norm


def contrasts(pred, cube, right):
    split = np.random.default_rng(411172).permutation(134).reshape(2, 67)
    scores, phases, valid = [], [], []
    for source, target in [split, split[::-1]]:
        assert not set(source) & set(target)
        p = pred[:, source].mean(1)
        y = cube[:, target]
        n = np.isfinite(y).sum(1)
        truth = np.nansum(y, axis=1) / n.clip(min=1)
        valid.append(n.min(axis=1) > 0)
        a = norm(np.diff(p))
        b = norm(np.diff(truth))
        scores.append(a @ b.T)
        phases.append(np.column_stack([(a * np.roll(b[right], shift, axis=1)).sum(1)
                                       for shift in range(a.shape[1])]))
    scores = np.mean(scores, axis=0)
    shifts = np.mean(phases, axis=0)
    valid = np.all(valid, axis=0)
    assert valid[right].all()
    diag = scores[np.arange(len(right)), right]
    np.testing.assert_allclose(shifts[:, 0], diag, atol=1e-10)
    candidate = np.arange(len(valid))
    allowed = valid & (candidate >= 8) & ((candidate[None, :] < right[:, None] - 17)
                                          | (candidate[None, :] >= right[:, None]))
    ahead = scores >= diag[:, None] - 1e-10
    phase = (shifts >= diag[:, None] - 1e-10).sum(1)
    season = allowed & (abs(candidate[None, :] - right[:, None]) <= 35)
    weekday = allowed & ((candidate[None, :] - right[:, None]) % 7 == 0)
    prior = allowed & (candidate <= right[:, None])
    results = dict(correlation=diag, phase=phase)
    for k, keep in [("all", allowed), ("season", season), ("weekday", weekday), ("prior", prior)]:
        results[k + "_n"] = keep.sum(1)
        results[k + "_rank"] = (keep & ahead).sum(1)
        results[k + "_hit5"] = (keep & ahead).sum(1) <= 5
    for name, sl in GROUPS.items():
        idx = np.arange(len(right))[sl]
        results["query_" + name] = ahead[:, right[idx]].sum(1)
    return pd.DataFrame(results)


def controls(right, cube):
    data = pd.DataFrame(cube.transpose(0, 2, 1).reshape(-1, 134))
    past = data.ffill().fillna(0).to_numpy().reshape(-1, 48, 134).transpose(0, 2, 1)
    for lag in (4, 7, 14):
        yield f"past_{lag}d", past[right - lag]
    yield "same_clock_mean", np.mean([past[right - lag] for lag in range(4, 18)], axis=0)
    yield "fixed_suffix", past[np.full(len(right), 7)]
    # Retrieve the nearest 48h pattern in earlier history, and use the fourth
    # subsequent day. All values precede the common two-day suffix.
    analogues = []
    encoded = norm(np.concatenate([past[:-1], past[1:]], axis=-1))
    for r in right:
        ends = np.arange(2, r-7)
        similarity = (encoded[ends - 1] * encoded[r-5]).sum(-1)
        best = ends[np.argmax(similarity, axis=0)]
        assert np.all(best + 4 <= r-4)
        analogues.append(past[best + 4, np.arange(134)])
    yield "causal_analogue", np.array(analogues)


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    origin, right, targets = load()
    out = []

    def add(key, pred):
        for lab, (cube, _, _) in targets.items():
            frame = contrasts(pred, cube, right)
            out.append(frame.assign(query=np.arange(1, 22), forecast=key, target=lab))

    for name, p in controls(right, targets["power"][0]):
        add(name, p)
    for path in sorted((BASE / "recall").glob("wind-*.npz")):
        with np.load(path) as v:
            np.testing.assert_array_equal(v["start"], origin)
            p = v["q"][..., 48:, 4].astype(float)
        add(path.stem.removeprefix("wind-"), p)
    data = pd.concat(out, ignore_index=True)
    rows = []
    for (model, lab), frame in data.groupby(["forecast", "target"]):
        for group, sl in GROUPS.items():
            v = frame.iloc[sl]
            row = dict(forecast=model, target=lab, group=group, n=len(v),
                       correlation=v.correlation.mean(), shift_top=(v.phase == 1).sum(),
                       query_top=(v["query_" + group] == 1).sum())
            for pool in ["all", "season", "weekday", "prior"]:
                row[pool + "_top"] = (v[pool + "_rank"] == 1).sum()
                row[pool + "_top5"] = v[pool + "_hit5"].sum()
                row[pool + "_median"] = v[pool + "_rank"].median()
                row[pool + "_min_n"] = v[pool + "_n"].min()
                row[pool + "_max_n"] = v[pool + "_n"].max()
            rows.append(row)
    summary = pd.DataFrame(rows)
    data.to_csv(DEST / "opposite.csv", index=False, float_format="%.9g")
    summary.to_csv(DEST / "opposite_summary.csv", index=False, float_format="%.9g")
    print(summary.query("target=='power' and group=='all'")[[
        "forecast", "correlation", "shift_top", "query_top", "all_top", "all_top5",
        "all_median", "season_top", "weekday_top", "prior_top"
    ]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
