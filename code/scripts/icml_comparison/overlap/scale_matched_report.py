"""Paired CPU summaries for matched Bolt training and forecast time units.

Scores and marginal bounds use the 90-minute target. Positive gains mean
that the alternative scored better than the specified direct reference.
Only the score under equal ranks is used for the conventional paired
comparison. Bounds across couplings are separate from bootstrap intervals.

The original training run uses 64 half-hour labels. Fine and coarse use
63 half-hour labels and their 21 non-overlapping means, respectively.
The method named original refers to the observed half-hourly context.
The columns lower and upper are bounds, score is the equal-rank CRPS,
mean_error is absolute error at the predictive mean, and abs_med_error
uses the arithmetic mean of the corresponding marginal medians.
Suffixes _lo and _hi give paired 95% resampling intervals, with the
three training seeds held fixed. The 28-day periods are a sensitivity
analysis for the main 14-day periods. This script uses no GPU.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from scale_checks import DRAWS, OUT, SEEDS, estimates, gain

DEST = OUT.parent / "coupling"
SCHEMES = ("original", "fine", "coarse")
METHODS = ("direct", "repeated", "original")
METRICS = ("lower", "score", "upper", "mean_error", "abs_med_error")
SHAPE = (len(SCHEMES), len(METHODS), len(METRICS))
SOURCES = ("sense", "uci")


def files(source, seed):
    return {
        (scheme, fold): DEST / f"{source}_tiny_{seed}_{fold}_0_{scheme}.npz"
        for scheme in SCHEMES
        for fold in (0, 1)
    }


def context_check(source):
    """Audit the training crop support before and after averaging triples."""
    from sampling import blocks, read

    d = read(source)
    clocks = np.isfinite(d["x"])
    # For every possible alignment, count finite readings removed because a
    # different reading in the same triple is missing. Precompute sums once.
    counts = np.pad(clocks.cumsum(axis=1, dtype=np.int32), [(0, 0), (1, 0)])
    triples = {}
    for phase in range(3):
        length = (clocks.shape[1] - phase) // 3
        x = clocks[:, phase : phase + 3 * length].reshape(len(clocks), length, 3)
        finite = x.all(2)
        triples[phase] = np.pad(finite.cumsum(axis=1, dtype=np.int32), [(0, 0), (1, 0)])
    n = complete = observed = after = 0
    for seed in SEEDS:
        for fold in (0, 1):
            for site, origin in blocks(d, fold, 0, seed):
                assert (d["fold"][site] == fold).all()
                assert (origin + 63 <= d["ends"][0]).all()
                assert ((counts[site, origin + 63] - counts[site, origin]) == 63).all()
                ok = counts[site, origin] - counts[site, origin - 336]
                n += len(site)
                complete += (ok == 336).sum()
                observed += ok.sum()
                for phase, cumulative in triples.items():
                    select = origin % 3 == phase
                    i, end = site[select], origin[select] // 3
                    after += 3 * (cumulative[i, end] - cumulative[i, end - 112]).sum()
    return dict(
        source=source,
        training_crops=n,
        complete_histories=complete,
        slots=n * 336,
        observed=observed,
        retained_after_grouping=after,
        extra_missing=observed - after,
        extra_missing_pct=100 * (observed - after) / (n * 336),
    )


def load(source, seeds):
    with np.load(OUT / f"{source}.npz") as f:
        day, j, group, fold = (f[k] for k in ("day", "j", "g", "fold"))
    with np.load(OUT / f"units_{source}_frozen.npz") as f:
        ids = f["ids"]
    assert np.all(np.diff(ids) > 0) and np.unique(j[ids]).size == len(group)
    checks = []
    runs = []
    for seed in seeds:
        fitted = []
        inputs = files(source, seed)
        for scheme in SCHEMES:
            parts, keys = [], []
            for train in (0, 1):
                with np.load(inputs[scheme, train]) as f:
                    case, values = f["ids"], f["loss"]
                indices = np.flatnonzero(fold[j[ids]] != train)
                np.testing.assert_array_equal(ids[indices], case)
                assert values.shape == (3, len(case), 5) and np.isfinite(values).all()
                assert (values >= -1e-8).all()
                assert (np.diff(values[:, :, :3], axis=2) >= -1e-8).all()
                np.testing.assert_array_equal(values[0, :, 0], values[0, :, 1])
                np.testing.assert_array_equal(values[0, :, 2], values[0, :, 1])
                if scheme == "original":
                    with np.load(OUT / f"units_{source}_tiny_{seed}_{train}_0.npz") as prior:
                        np.testing.assert_array_equal(prior["ids"], ids)
                        saved = prior["values"][:, :, indices]
                    for ix, col in [(0, 1), (1, 4)]:
                        diff = np.abs(saved[:, ix] - values[:, :, col])
                        checks.append(
                            dict(
                                source=source,
                                seed=seed,
                                fold=train,
                                metric=METRICS[col],
                                mean_difference=diff.mean(),
                                max_difference=diff.max(),
                            )
                        )
                        np.testing.assert_allclose(
                            saved[:, ix], values[:, :, col], atol=0.001, rtol=0.00001
                        )
                parts.append(values)
                keys.append(case)
            order = np.argsort(np.concatenate(keys))
            np.testing.assert_array_equal(np.concatenate(keys)[order], ids)
            fitted.append(np.concatenate(parts, axis=1)[:, order])
        runs.append(np.stack(fitted))
    data = np.stack(runs)
    assert data.shape == (len(seeds), 3, 3, len(ids), 5)
    return data, day[ids], j[ids], group, pd.DataFrame(checks)


def interval(row, label, values):
    point = values[0]
    lo, hi = np.percentile(values[1 : DRAWS + 1], [2.5, 97.5])
    seeds = values[DRAWS + 1 :]
    row[label] = point
    row[label + "_lo"] = lo
    row[label + "_hi"] = hi
    row[label + "_seed_min"] = seeds.min()
    row[label + "_seed_max"] = seeds.max()


def summarize(source, seeds=SEEDS):
    data, day, j, group, checks = load(source, seeds)
    labels = dict(
        source=source,
        cases=len(j),
        series=len(group),
        clusters=len(np.unique(group)),
        n_seeds=len(seeds),
    )
    by_site = np.stack([data[:, :, :, j == site].mean(axis=3) for site in range(len(group))])
    by_seed = by_site.mean(0)
    pooled = data.mean(0).transpose(2, 0, 1, 3).reshape(len(j), -1)
    tables, pairs, shifts = [], [], []
    for block in (14, 28):
        site, draws = estimates(pooled, day, j, group, block)
        site = site.reshape(len(group), *SHAPE)
        totals = np.concatenate([site.mean(0, keepdims=True), draws.reshape(-1, *SHAPE), by_seed])
        np.testing.assert_allclose(by_seed.mean(0), totals[0])
        for a, scheme in enumerate(SCHEMES):
            for b, method in enumerate(METHODS):
                row = dict(**labels, block=block, scheme=scheme, method=method)
                for col, metric in enumerate(METRICS):
                    interval(row, metric, totals[:, a, b, col])
                tables.append(row)

        def compare(ref, alt, method, block=block, totals=totals, site=site):
            direct = totals[:, ref, 0]
            other = totals[:, alt, method]
            baseline = direct[:, 1]
            assert (baseline > 0).all()
            delta = site[:, ref, 0, 1] - site[:, alt, method, 1]
            row = dict(
                **labels,
                block=block,
                reference_scheme=SCHEMES[ref],
                reference_method="direct",
                alternative_scheme=SCHEMES[alt],
                alternative_method=METHODS[method],
                series_wins=(delta > 0).sum(),
                cluster_wins=(np.bincount(group, weights=delta) > 0).sum(),
                series_guaranteed_wins=(site[:, ref, 0, 1] > site[:, alt, method, 2]).sum(),
                series_guaranteed_losses=(site[:, ref, 0, 1] < site[:, alt, method, 0]).sum(),
            )
            for label, col in (("gain_pct", 1), ("gain_floor_pct", 2), ("gain_ceiling_pct", 0)):
                interval(row, label, gain(baseline, other[:, col]))
            interval(row, "reverse_gain_pct", gain(other[:, 1], baseline))
            interval(row, "points", baseline - other[:, 1])
            interval(row, "points_floor", baseline - other[:, 2])
            interval(row, "points_ceiling", baseline - other[:, 0])
            interval(row, "mean_error_gain_pct", gain(direct[:, 3], other[:, 3]))
            interval(row, "med_error_gain_pct", gain(direct[:, 4], other[:, 4]))
            pairs.append(row)

        for ref in range(3):
            for method in (1, 2):
                compare(ref, ref, method)
        for method in (0, 1, 2):
            compare(2, 1, method)
        compare(1, 2, 1)

        for ref, alt in [(2, 1), (0, 1)]:
            diff0 = site[:, ref, 0, 1] - site[:, ref, 1, 1]
            diff1 = site[:, alt, 0, 1] - site[:, alt, 1, 1]
            diff_seed = by_site[:, :, :, 0, 1] - by_site[:, :, :, 1, 1]
            switches = (diff_seed[:, :, ref] < 0) & (diff_seed[:, :, alt] > 0)
            safe0 = site[:, ref, 0, 1] < site[:, ref, 1, 0]
            safe1 = site[:, alt, 0, 1] > site[:, alt, 1, 2]
            cluster0 = np.bincount(group, weights=diff0)
            cluster1 = np.bincount(group, weights=diff1)
            row = dict(
                **labels,
                block=block,
                reference_scheme=SCHEMES[ref],
                alternative_scheme=SCHEMES[alt],
                series_switch=((diff0 < 0) & (diff1 > 0)).sum(),
                series_opposite_switch=((diff0 > 0) & (diff1 < 0)).sum(),
                series_guaranteed_switch=(safe0 & safe1).sum(),
                series_switch_seed_min=switches.sum(0).min(),
                series_switch_seed_max=switches.sum(0).max(),
                series_switch_every_seed=switches.all(1).sum(),
                cluster_switch=((cluster0 < 0) & (cluster1 > 0)).sum(),
            )

            def paired_effect(scores):
                return gain(scores[:, 0, 1], scores[:, 1, 1])

            before, after = totals[:, ref], totals[:, alt]
            interval(row, "shift_pp", paired_effect(after) - paired_effect(before))
            interval(
                row,
                "shift_points_floor",
                after[:, 0, 1] - after[:, 1, 2] - before[:, 0, 1] + before[:, 1, 0],
            )
            interval(
                row,
                "shift_points_ceiling",
                after[:, 0, 1] - after[:, 1, 0] - before[:, 0, 1] + before[:, 1, 2],
            )
            interval(
                row,
                "shift_floor_pp",
                gain(after[:, 0, 1], after[:, 1, 2]) - gain(before[:, 0, 1], before[:, 1, 0]),
            )
            interval(
                row,
                "shift_ceiling_pp",
                gain(after[:, 0, 1], after[:, 1, 0]) - gain(before[:, 0, 1], before[:, 1, 2]),
            )
            interval(
                row,
                "shift_points",
                after[:, 0, 1] - after[:, 1, 1] - before[:, 0, 1] + before[:, 1, 1],
            )
            shifts.append(row)
    tables = pd.DataFrame(tables)
    pairs = pd.DataFrame(pairs)
    shifts = pd.DataFrame(shifts)
    if len(seeds) == len(SEEDS):
        prior = pd.read_csv(OUT / f"units_{source}.csv")
        prior = prior[(prior.metric == "crps") & (prior.arm == "disjoint")].set_index("kind")
        orig = tables.query("block == 14 and scheme == 'original'").set_index("method")
        for m, old in zip(METHODS, ["coarse", "repeated", "original"], strict=True):
            np.testing.assert_allclose(
                orig.loc[m, "score"], prior.loc["score_" + old, "estimate"], atol=1e-4
            )
        effect = pairs.query(
            "block == 14 and reference_scheme == 'original' and alternative_method == 'repeated'"
        )
        np.testing.assert_allclose(
            effect[["gain_pct", "gain_pct_lo", "gain_pct_hi"]].to_numpy().ravel(),
            prior.loc["gain_repeated", ["estimate", "low", "high"]].to_numpy(dtype=float),
            atol=0.001,
        )
    return dict(scores=tables, pairs=pairs, shifts=shifts, prior=checks)


def show(result):
    display = {
        "scores": ["source", "scheme", "method", "lower", "score", "upper"],
        "pairs": [
            "reference_scheme",
            "alternative_scheme",
            "alternative_method",
            "gain_pct",
            "gain_pct_lo",
            "gain_pct_hi",
            "gain_floor_pct",
            "gain_ceiling_pct",
        ],
        "shifts": [
            "reference_scheme",
            "alternative_scheme",
            "series_switch",
            "series_guaranteed_switch",
            "cluster_switch",
            "shift_pp",
            "shift_pp_lo",
            "shift_pp_hi",
            "shift_floor_pp",
            "shift_ceiling_pp",
        ],
    }
    for name, cols in display.items():
        df = result[name]
        print(df.loc[df.block == 14, cols].round(3).to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--wait", type=float, default=0, help="Seconds to wait for completed GPU archives"
    )
    p.add_argument("--preview", action="store_true", help="Report available seeds without writing")
    args = p.parse_args()
    os.umask(0o077)
    limit = time.monotonic() + args.wait
    outputs = []
    for source in SOURCES:
        while True:
            seeds = [s for s in SEEDS if all(f.is_file() for f in files(source, s).values())]
            if len(seeds) == len(SEEDS) or args.preview:
                break
            if time.monotonic() >= limit:
                raise TimeoutError(f"{source} has complete seeds {seeds}")
            time.sleep(3)
        if not seeds:
            continue
        print(source, seeds, flush=True)
        result = summarize(source, seeds)
        if not args.preview:
            result["contexts"] = pd.DataFrame([context_check(source)])
        show(result)
        outputs.append(result)
    if args.preview:
        return
    for name in outputs[0]:
        df = pd.concat([o[name] for o in outputs], ignore_index=True)
        file = DEST / f"scale_matched_{name}.csv"
        tmp = file.with_suffix(f".{os.getpid()}.partial")
        df.to_csv(tmp, index=False)
        tmp.replace(file)


if __name__ == "__main__":
    main()
