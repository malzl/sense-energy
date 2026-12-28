"""Check aggregate fold scores and reconstruct comparisons at four issue times."""

import argparse
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from timing_design import BLOCKS, EARLY_MODES, MODES, SEEDS, STEPS, TIMES, assign, reassign

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
OUT = Path(os.environ.get("AUDIT_OUTPUTS", HERE.parent / "outputs")) / "issue_times"
FIG = Path(os.environ.get("AUDIT_FIGURES", HERE.parent / "figures"))
COLS = [
    "source",
    "mode",
    "seed",
    "fold",
    "epoch",
    "used",
    "assigned",
    "evaluated",
    "n",
    "crps",
    "later",
]
META = ["source", "mode", "seed", "epoch"]


def read_runs(root, early, panels, seeds=SEEDS):
    """Select complete runs only. Split CPU runs have one separate table per fold."""
    frames = []
    modes = EARLY_MODES if early else MODES
    base = root / ("early" if early else "bolt")
    for seed in seeds:
        names = [f"{s}_{mode}_{seed}" for s, mode in product(panels, modes)]
        files = [base / f"{name}.csv" for name in names]
        if early and not all(f.exists() for f in files):
            files = [root / "early_cpu" / f"{name}_{h}.csv" for name, h in product(names, range(4))]
        for path in files:
            frame = pd.read_csv(path)
            assert frame.columns.tolist() == COLS
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def validate(df, early, panels, seeds=SEEDS):
    """Check all combinations of fits, evaluation times and assignments."""
    modes = EARLY_MODES if early else MODES
    assert df.columns.tolist() == COLS
    assert set(df.source) == set(panels) and set(df["mode"]) == set(modes)
    assert set(df.seed) == set(seeds) and set(df.epoch) == set(STEPS)
    assert set(df.assigned) == set(df.evaluated) == set(TIMES)
    assert set(df.fold) == set(range(4)) and df.used.dtype == bool
    assert not df.duplicated(COLS[:8]).any()
    assert len(df) == len(panels) * len(modes) * len(seeds) * 4 * len(STEPS) * 2 * 4 * 4
    assert np.isfinite(df.crps).all() and (df.crps >= 0).all()
    assert ((df.epoch == max(STEPS)) == df.later.notna()).all()
    z = df[df.epoch == max(STEPS)]
    assert np.isfinite(z.later).all() and (z.later >= 0).all()
    assert (z.groupby(["source", "mode", "seed", "fold", "evaluated"]).later.nunique() == 1).all()  # noqa: PD101
    for (source, seed), g in df.groupby(["source", "seed"]):
        assigned, fold = (reassign if early else assign)(BLOCKS[source] * 4, seed)
        for (h, used), group in g.groupby(["fold", "used"]):
            counts = np.bincount(assigned[(fold != h) == used])
            assert counts.min() > 0
            expected = group.assigned.map(dict(zip(TIMES, counts, strict=True)))
            np.testing.assert_array_equal(group.n, expected)


def matrix(group, used):
    sub = group[group.used == used].copy()
    sub["total"] = sub.n * sub.crps
    q = sub.groupby(["assigned", "evaluated"])[["n", "total"]].sum()
    return (q.total / q.n).unstack().loc[list(TIMES), list(TIMES)].to_numpy()


def later(group):
    # Every fold contributes just once at a given issue time.
    rows = group.drop_duplicates(["fold", "evaluated"])
    assert len(rows) == 16
    return rows.groupby("evaluated").later.mean().loc[list(TIMES)].to_numpy()


def balanced(df):
    rates, details = [], []
    for key, g in df.groupby(META):
        meta = dict(zip(META, key, strict=True))
        used, withheld = matrix(g, True), matrix(g, False)
        gain = withheld - used
        for i, j in np.ndindex(4, 4):
            details.append(
                dict(
                    **meta,
                    assigned=TIMES[i],
                    evaluated=TIMES[j],
                    used=used[i, j],
                    withheld=withheld[i, j],
                    benefit=gain[i, j],
                )
            )
        diagonal = gain.diagonal().mean()
        rest = gain[~np.eye(4, dtype=bool)].mean()
        last = later(g)

        def relative(v):
            return 100 * (1 - v[-1] / v[0])

        rates.append(
            dict(
                **meta,
                diag=diagonal,
                other=rest,
                gap=diagonal - rest,
                used=used.mean(),
                withheld=withheld.mean(),
                later=last.mean(),
                early=last[0],
                midnight=last[-1],
                update=relative(last),
                used_gain=relative(used.mean(0)),
                withheld_gain=relative(withheld.mean(0)),
            )
        )
    rates = pd.DataFrame(rates)
    cells = (
        pd.DataFrame(details)
        .drop(columns="seed")
        .groupby(["source", "epoch", "mode", "assigned", "evaluated"], as_index=False)
        .mean()
    )
    means = rates.drop(columns="seed").groupby(["source", "epoch", "mode"], as_index=False).mean()
    return rates, means, cells


def compare(balanced_data, early_data):
    balanced_data = balanced_data[balanced_data.seed.isin(early_data.seed)]
    rows = []
    for fit, df in [("reweighted", balanced_data), ("refitted", early_data)]:
        for key, g in df[df["mode"].isin(EARLY_MODES)].groupby(META):
            meta = dict(zip(META, key, strict=True))
            z, _ = reassign(4 * BLOCKS[meta["source"]], meta["seed"])
            share = np.bincount(z) / len(z)
            for selection, values in [
                ("used", share @ matrix(g, True)),
                ("withheld", share @ matrix(g, False)),
                ("later", later(g)),
            ]:
                if selection == "later" and meta["epoch"] != 16:
                    continue
                rows.append(
                    dict(
                        **meta,
                        fit=fit,
                        selection=selection,
                        share=share[0],
                        early=values[0],
                        seventeen=values[1],
                        evening=values[2],
                        midnight=values[3],
                    )
                )
    rates = pd.DataFrame(rows)
    means = (
        rates.drop(columns="seed")
        .groupby(["source", "mode", "epoch", "fit", "selection"], as_index=False)
        .mean()
    )

    def differences(frame):
        frame["gain"] = 100 * (1 - frame.midnight / frame.early)
        keys = ["source", "mode", "epoch", "fit"] + (["seed"] if "seed" in frame else [])
        gains = frame.pivot(index=keys, columns="selection", values="gain").reset_index()
        gains["difference"] = gains.withheld - gains.used
        return gains

    return dict(
        early_comparisons=differences(means),
        early_allocations=differences(rates),
        early_scores=means,
        early_fits=rates,
    )


def later_intervals(rates):
    """Compare representations within repetitions on the same later dates (Appendix J.3)."""
    from scipy.stats import t

    final = rates[(rates.epoch == 16) & rates["mode"].isin(EARLY_MODES)]
    paired = final.pivot(index=["source", "seed"], columns="mode", values="later")
    assert paired.notna().all().all()
    changes = paired.issue_lead - paired.target_clock
    result = changes.groupby(level="source").agg(["count", "mean", "std", "min", "max"])
    assert (result["count"] == len(SEEDS)).all()
    half = t.ppf(0.975, df=result["count"] - 1) * result["std"] / np.sqrt(result["count"])
    result["lower"] = result["mean"] - half
    result["upper"] = result["mean"] + half
    result["positive"] = (changes > 0).groupby(level="source").sum()
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--public-runs", action="store_true", help="Summarise the new Portuguese fits"
    )
    parser.add_argument(
        "--balanced-only", action="store_true", help="Omit the refits with an early majority"
    )
    args = parser.parse_args()
    panels = ["uci"] if args.public_runs else list(BLOCKS)

    def get(early):
        if args.public_runs:
            data = read_runs(OUT, early, panels)
        else:
            data = pd.read_csv(TABLES / ("early.csv" if early else "balanced.csv"))
        seeds = SEEDS
        if early and not args.public_runs:
            seeds = sorted(data.seed.unique().tolist())
            assert seeds and set(seeds) <= set(SEEDS)
            print("Unequal allocation seeds", seeds)
        validate(data, early, panels, seeds)
        return data

    base = get(False)
    rates, means, cells = balanced(base)
    from issue_figure import calculate, plot, plot_wide

    effects = pd.DataFrame(calculate(cells))
    results = dict(bolt_rates=rates, bolt_cells=cells, bolt_means=means, bolt_effects=effects)
    results["later_intervals"] = later_intervals(rates)
    if not args.balanced_only and (args.public_runs or (TABLES / "early.csv").exists()):
        results.update(compare(base, get(True)))
    folder = OUT / ("public" if args.public_runs else "reference")
    folder.mkdir(exist_ok=True, parents=True)
    for name, frame in results.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    print(means[means.epoch == 16].round(4).to_string(index=False))
    primary = means[(means.epoch == 16) & means["mode"].isin(EARLY_MODES)]
    for column in ("gap", "later"):
        values = primary.pivot(index="source", columns="mode", values=column)
        print(f"Reduction in {column} (%)")
        print((100 * (1 - values.target_clock / values.issue_lead)).round(3))
    if "early_comparisons" in results:
        print(results["early_comparisons"].query("epoch==16").round(3).to_string(index=False))
    if not args.public_runs:
        FIG.mkdir(parents=True, exist_ok=True)
        plot(cells, FIG)
        plot_wide(cells, FIG)


if __name__ == "__main__":
    main()
