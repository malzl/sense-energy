"""Reproduce the contrasts from aggregate scores. Only NumPy and pandas are needed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ["native", "repeat3", "repeat2", "short"]
SCORES = [k + "_" + v for v in ["25", "3"] for k in ARMS]


def aggregate(frame, task, benchmark, head, windows=None):
    """Group scores over observed target slots. Keep both calendar halves if comparable."""
    parts = {"all": frame}
    if windows is not None:
        cut = windows // 2
        dates = frame.groupby("window").start
        valid = (
            dates.nunique().max() == 1
            and dates.first().is_monotonic_increasing
            and dates.first().is_unique
        )
        early = frame.window < cut
        if valid and early.any() and (~early).any():
            parts.update(early=frame[early], late=frame[~early])
    for period, f in parts.items():
        columns = [s for s in SCORES if s in f]
        scores = np.average(f[columns].clip(lower=0.0), weights=f.n, axis=0)
        assert np.isfinite(scores).all() and (scores > 0).all()
        yield dict(
            benchmark=benchmark,
            head=head,
            task=task,
            period=period,
            cases=len(f),
            targets=f.n.sum(),
            **dict(zip(columns, scores, strict=True)),
        )


def log_ratio(f, k):
    return np.log(f[k + "_25"] / f[k + "_3"])


def compare(f, k="repeat3"):
    a, b = log_ratio(f, "native"), log_ratio(f, k)
    flip = a * b < 0
    large = flip & (np.minimum(abs(a), abs(b)) > np.log(1.05))
    return dict(
        tasks=len(a),
        native_pct=-100 * np.expm1(a.mean()),
        changed_pct=-100 * np.expm1(b.mean()),
        reversals=int(flip.sum()),
        larger=int(large.sum()),
    )


def check(path, reference=False):
    df = pd.read_csv(path)
    assert (df[SCORES] > 0).all().all() and np.isfinite(df[SCORES]).all().all()
    assert not df.duplicated(["benchmark", "task", "head", "period"]).any()
    fmeta = pd.read_csv(HERE / "fev_tasks.csv").set_index("task_name")
    gmeta = pd.read_csv(HERE / "gift_tasks.csv").set_index("task")
    f = df[df.benchmark == "fev"].set_index("task")
    a = f[f.period == "all"]
    e = f[f.period == "early"]
    late = f[f.period == "late"].loc[e.index]
    g = df[(df.benchmark == "gift") & (df["head"] == "standard")].set_index("task")
    c = df[(df.benchmark == "gift") & (df["head"] == "continuous")].set_index("task")
    assert set(a.index) == set(fmeta.index) and set(g.index) == set(gmeta.index)
    assert set(c.index) == set(gmeta[gmeta.horizon * 3 <= 1024].index)
    assert len(df) == 424 and (len(a), len(e), len(late), len(g), len(c)) == (100, 86, 86, 97, 55)
    assert (a.cases.sum(), a.targets.sum()) == (19934, 1385251)
    assert (g.cases.sum(), g.targets.sum()) == (5139, 1417353)
    assert (g.cases == gmeta.loc[g.index, "n"]).all()
    assert (g.targets == gmeta.loc[g.index, "valid_targets"]).all()
    assert (e.cases + late.cases == a.loc[e.index, "cases"]).all()
    assert (e.targets + late.targets == a.loc[e.index, "targets"]).all()
    for col in SCORES:
        np.testing.assert_allclose(
            (e[col] * e.targets + late[col] * late.targets) / (e.targets + late.targets),
            a.loc[e.index, col],
            rtol=1.0e-10,
        )
    np.testing.assert_allclose(
        g.loc[c.index, [k + "_3" for k in ARMS]], c[[k + "_3" for k in ARMS]]
    )
    flags = fmeta.loc[a.index, "flag"]
    assert flags.sum() == 10 and fmeta.loc[flags.index[flags], "family"].nunique() == 5
    results = []
    for label, sub in [
        ("fev", a),
        ("fev flagged", a[flags]),
        ("fev remaining", a[~flags]),
        ("GIFT", g),
        ("GIFT short", g.loc[c.index]),
        ("GIFT longer", g.drop(c.index)),
        ("GIFT short continuous", c),
    ]:
        for k in ARMS[1:]:
            results.append(dict(sample=label, input=k, **compare(sub, k)))
    print("Positive percentages mean lower CRPS for TimesFM 2.5 than TimesFM 3.")
    print(pd.DataFrame(results).round(3).to_string(index=False))
    u, v, w, z = (
        log_ratio(e, "native"),
        log_ratio(e, "repeat3"),
        log_ratio(late, "native"),
        log_ratio(late, "repeat3"),
    )
    common = (u * v < 0) & (w * z < 0) & (u * w > 0)
    margin = np.minimum.reduce([abs(s) for s in (u, v, w, z)]) > np.log(1.05)
    print(
        f"Reversal in the same direction in both halves: {common.sum()}/{len(e)}. "
        f"Above 1.05 in every comparison: {(common & margin).sum()}."
    )
    d = log_ratio(a, "repeat3") - log_ratio(a, "native")
    diff = 100 * np.expm1(d[flags].mean() - d[~flags].mean())
    print(f"Relative increase in CRPS ratio on flagged tasks: {diff:.2f}%.")
    families = fmeta.loc[a.index, "family"]
    ids, family_id = np.unique(families, return_inverse=True)
    wt = np.random.default_rng(128117).exponential(size=(4999, len(ids)))[:, family_id]

    def group(mask):
        return (wt[:, mask] @ d[mask].to_numpy()) / wt[:, mask].sum(1)

    lo, hi = 100 * np.expm1(np.percentile(group(flags) - group(~flags), [2.5, 97.5]))
    print(f"Central 95% of source reweightings: {lo:.1f} to {hi:.1f}%.")
    pooled = compare(a.loc[e.index])["reversals"]
    both = (
        (log_ratio(g, "repeat3") * log_ratio(g, "native") < 0)
        & (g.repeat3_25 > g.native_25)
        & (g.repeat3_3 > g.native_3)
    ).sum()
    print(f"Changes of order among eligible fev tasks after pooling: {pooled}/{len(e)}.")
    print(f"GIFT reversals with higher CRPS for both versions: {both}.")
    kdd = (100 * (1 - a.repeat3_25 / a.native_25)).loc[["kdd_cup_2022_30T", "kdd_cup_2022_10T"]]
    print(
        f"CRPS reduction for TimesFM 2.5 after repetition on KDD, 30 and 10 minutes: {kdd.iloc[0]:.1f}% and {kdd.iloc[1]:.1f}%."
    )
    if reference:
        assert pooled == 32 and both == 14
        np.testing.assert_array_equal(kdd.round(1), [82.3, -112.7])
        assert (round(lo, 1), round(hi, 1)) == (18.9, 87.8)
        for frame, count, larger in [
            (a, 35, 10),
            (a[flags], 7, 5),
            (a[~flags], 28, 5),
            (g, 30, 4),
            (g.loc[c.index], 26, 1),
            (g.drop(c.index), 4, 3),
            (c, 21, 2),
        ]:
            s = compare(frame)
            assert (s["reversals"], s["larger"]) == (count, larger)
        assert common.sum() == 13 and (common & margin).sum() == 0
        for frame, original, repeated in [
            (a, -1.0, -1.3),
            (a[flags], 27.4, -4.0),
            (a[~flags], -4.7, -1.0),
            (g, -6.3, -11.4),
            (g.loc[c.index], -2.4, -3.7),
            (g.drop(c.index), -11.6, -22.4),
            (c, -2.7, -2.7),
        ]:
            s = compare(frame)
            assert round(s["native_pct"], 1) == original and round(s["changed_pct"], 1) == repeated
        assert round(diff, 1) == 48.5
        print("All checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scores",
        type=Path,
        help="Alternative aggregate file. Report estimates without requiring identical predictions.",
    )
    args = p.parse_args()
    check(args.scores or HERE / "scores.csv", reference=args.scores is None)
