"""Figure 4. Calculate predicted and measured gaps from the existing experiments."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = Path(os.environ.get("AUDIT_TABLES", HERE / "tables"))
PASSES = (1, 2, 4, 8, 16)
SHARES = {
    "bolt_time": (10, 30, 50, 70, 90),
    "bolt_history": (50, 70),
    "c2_rate6": (70,),
    "c2_rate5": (70,),
}
KEYS = ["data", "comparison", "epoch", "share"]


def calculate(d):
    """The prediction uses four means from the equal-share fit only."""
    s = d.share / 100
    v50 = 100 * (1 - (d.m12 + d.m22) / (d.m11 + d.m21))
    v = 100 * (1 - (s * d.m12 + (1 - s) * d.m22) / (s * d.m11 + (1 - s) * d.m21))
    return v50 - v


def load(tables=TABLES):
    mat = pd.read_csv(tables / "preference.csv")
    assert len(mat) == 40
    sources = []
    for name, file in [
        ("bolt_time", "mix"),
        ("bolt_history", "study_history"),
        ("c2_rate6", "modern"),
        ("c2_rate5", "modern"),
    ]:
        d = pd.read_csv(tables / (file + ".csv"))
        if file == "modern":
            d = d[(d.model == "chronos2") & (d.rate == int(name[-1])) & (d.epoch > 0)].copy()
            d["shift"] = d.predicted_distortion
        d["comparison"] = name
        sources.append(d[KEYS + ["reused", "withheld", "distortion", "shift", "g"]])
    pts = pd.concat(sources, ignore_index=True)
    full = pts.merge(mat, on=KEYS[:3], how="left", validate="many_to_one")
    assert not full.isna().any().any()
    assert not full.duplicated(KEYS).any()
    full["prediction"] = calculate(full)
    full["measured"] = full.withheld - full.reused
    np.testing.assert_allclose(full.prediction, full["shift"], atol=1e-8)
    np.testing.assert_allclose(full.measured, full.distortion, atol=1e-8)
    np.testing.assert_allclose(full.g, (full.m12 + full.m21 - full.m11 - full.m22) / 2, atol=1e-8)
    return full.drop(columns=["shift", "distortion"]).sort_values(KEYS).reset_index(drop=True)


def from_scores(folder, src):
    """Reconstruct the matrices and fivefold estimates without training any model."""
    matrices, scores = [], []
    for name, shares in SHARES.items():

        def file(seed, share, name=name):
            if name == "bolt_time":
                return folder / f"grid_{src}_tiny_{seed}_{share}.npz"
            if name == "bolt_history":
                return folder / f"study_{src}_history_{seed}_{share}.npz"
            return folder / f"modern_{src}_{seed}_{share}_{name[-1]}.npz"

        history = name == "bolt_history"
        first, folds = (6100, range(6101, 6106)) if history else (718, range(840, 845))
        with np.load(file(first, 50), allow_pickle=False) as d:
            assert d["train"].all() and d["tagged"].all()
            b, day, site = d["bit"].astype(int), d["day"], d["site"]
            ids = np.arange(len(b))
            for e in PASSES:
                cr = d[f"cr_{e}"].astype(float)
                matrix = np.stack([cr[ids, b], cr[ids, 1 - b]]).mean(axis=1)
                matrices.append([src, name, e, *matrix.ravel()])
        for share in shares:
            losses = {e: [] for e in PASSES}
            train = []
            for seed in folds:
                with np.load(file(seed, share), allow_pickle=False) as d:
                    np.testing.assert_array_equal(day, d["day"])
                    np.testing.assert_array_equal(site, d["site"])
                    train.append(d["train"])
                    for e in PASSES:
                        losses[e].append(d[f"cr_{e}"].astype(float))
            mask = np.stack(train)
            assert np.all(mask.sum(axis=0) == 4)
            for e in PASSES:
                by_fit = np.stack(losses[e])

                def gain(selected, by_fit=by_fit):
                    a, b = by_fit[selected].reshape(-1, 2).mean(axis=0)
                    return 100 * (1 - b / a)

                scores.append([src, name, e, share, gain(mask), gain(~mask)])
    return (
        pd.DataFrame(matrices, columns=KEYS[:3] + ["m11", "m12", "m21", "m22"]),
        pd.DataFrame(scores, columns=KEYS + ["reused", "withheld"]),
    )


def rankings(d):
    """Compare the two rankings from one fit with the rankings after refitting."""
    s = d.share / 100
    equal = (d.m11 - d.m12 + d.m21 - d.m22) / 2
    weighted = s * (d.m11 - d.m12) + (1 - s) * (d.m21 - d.m22)
    if not (d[["m11", "m21"]] > 0).all().all():
        raise ValueError("Both reference mean losses must be positive.")
    return d.assign(
        predicted_reversal=equal * weighted < 0,
        observed_reversal=d.reused * d.withheld < 0,
    )


def report(d):
    for label, rows in [
        ("All", d),
        ("Unequal", d[d.share != 50]),
        ("70%", d[d.share == 70]),
        ("Equal", d[d.share == 50]),
    ]:
        p, y = rows.prediction, rows.measured
        print(
            label,
            "n",
            len(rows),
            "absolute error",
            round((p - y).abs().mean(), 4),
            "zero prediction",
            round(y.abs().mean(), 4),
        )
        if label in ("Unequal", "70%"):
            print(
                "Correct direction",
                (np.sign(p) == np.sign(y)).sum(),
                "closer than zero",
                ((p - y).abs() < y.abs()).sum(),
            )
    rows = rankings(d[d.share != 50])
    print("Correct direction from training shares alone", ((rows.share - 50) * rows.measured > 0).sum())
    history = rows.comparison == "bolt_history"
    for label, subset in [
        ("More early forecasts", rows[~history & (rows.share > 50)]),
        ("More midnight forecasts", rows[~history & (rows.share < 50)]),
        ("More short histories", rows[history]),
    ]:
        counts = pd.crosstab(subset.predicted_reversal, subset.observed_reversal)
        print(label)
        print(counts.reindex(index=[False, True], columns=[False, True], fill_value=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores", type=Path, help="Local output directory for the Portuguese fits"
    )
    parser.add_argument("--csv", type=Path, help="Optional destination for all plotted values")
    args = parser.parse_args()
    points = load()
    report(points)
    if args.csv:
        points.to_csv(args.csv, index=False)
    if args.scores:
        cells, folds = from_scores(args.scores, "uci")
        for frame, keys in [(cells, KEYS[:3]), (folds, KEYS)]:
            actual = frame.set_index(keys).sort_index()
            old = points[points.data == "uci"].drop_duplicates(keys).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(actual, old[actual.columns], atol=1e-6, rtol=1e-6)
        print("Verified predictions and fivefold gaps from saved Portuguese scores.")
