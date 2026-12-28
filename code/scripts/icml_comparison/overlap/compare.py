"""Case-paired CRPS differences, condition interactions and leaderboard inversions."""

import argparse
import os

import numpy as np
import pandas as pd
from sampling import ARMS, DOSES, OUT, SEEDS, SIZES, SOURCES, read


def matched(source, d, seeds):
    n = len(d["j"])
    f = d["fold"][d["j"]]
    result = {}
    for m in SIZES:
        frozen = read(f"{source}_{m}_frozen")["score"]
        result[m + "_frozen"] = np.broadcast_to(frozen, (len(seeds), len(DOSES), n))
        vals = []
        for seed in seeds:
            raw = np.stack(
                [
                    [read(f"{source}_{m}_{seed}_{fold}_{period}")["score"] for fold in [0, 1]]
                    for period in [0, 1]
                ]
            )
            assert raw.shape == (2, 2, len(DOSES), n)
            # Other sites first, then own sites, for the historical and contemporary windows.
            z = np.stack(
                [np.where((f == i)[None, :], raw[k, 0], raw[k, 1]) for k in (0, 1) for i in (1, 0)]
            )
            vals.append(z)
        scores = np.stack(vals, axis=1)
        result.update({m + "_" + arm: a for arm, a in zip(ARMS, scores, strict=True)})
    ctrl = read("sense_refs") if source == "sense" else {**read("uci_trees"), **read("uci_lear")}
    result.update(
        {name: np.broadcast_to(a, (len(seeds), len(DOSES), n)) for name, a in ctrl.items()}
    )
    assert all(
        v.shape == (len(seeds), len(DOSES), n) and np.isfinite(v).all() for v in result.values()
    )
    return result


def compare(source, d, scores, seeds, mask, sample, block=14, draws=3999):
    from experiments import boot

    names = list(scores)
    # All methods use the same bootstrap weights, training seed draw and calendar blocks.
    x = np.stack(list(scores.values()), axis=-1).transpose(2, 0, 1, 3)[mask].astype(float)
    day = d["day"][mask]
    s = d["j"][mask]
    j = np.unique(s, return_inverse=True)[1]
    g = d["g"][s]
    site, b = boot(x.reshape(len(s), -1), day, j, g, draws=draws, block=block, seed=7891)
    site = site.reshape(len(site), *x.shape[1:])
    b = b.reshape(len(b), *x.shape[1:])
    seed_means = site.mean(0)
    rng = np.random.default_rng(7892)
    w = rng.dirichlet(np.ones(len(seeds)), size=draws)
    # Fixed-seed means and a sensitivity jointly reweighting the fitted seeds.
    bs = b.mean(1)
    both = np.einsum("nk,nkij->nij", w, b)
    pooled = site.mean(1)
    means = pooled.mean(0)
    rows = []
    diffs = []
    flips = []
    byseed = []
    for epoch, dose in enumerate(DOSES):
        info = dict(
            source=source,
            sample=sample,
            block=block,
            seeds=len(seeds),
            dose=dose,
            cases=len(day),
            series=len(site),
            dates=len(np.unique(day)),
            groups=len(np.unique(g)),
        )
        for k, name in enumerate(names):
            lo, hi = np.percentile(bs[:, epoch, k], [2.5, 97.5])
            rows.append(
                dict(
                    **info,
                    name=name,
                    mean=means[epoch, k],
                    low=lo,
                    high=hi,
                    seed_min=seed_means[:, epoch, k].min(),
                    seed_max=seed_means[:, epoch, k].max(),
                )
            )
            for seed, v in zip(seeds, seed_means[:, epoch, k], strict=True):
                byseed.append(dict(**info, name=name, seed=seed, mean=v))

        def stats(contrast, labels, model, arm, ref, reference=None, epoch=epoch, info=info):
            m = np.zeros(len(names))
            for key, sign in labels.items():
                m[names.index(key)] += sign
            delta = means[epoch] @ m
            reps = bs[:, epoch] @ m
            lo, hi = np.percentile(reps, [2.5, 97.5])
            joint = both[:, epoch] @ m
            jl, jh = np.percentile(joint, [2.5, 97.5])
            by = pooled[:, epoch] @ m
            sd = seed_means[:, epoch] @ m
            result = dict(
                **info,
                kind=contrast,
                model=model,
                arm=arm,
                reference=ref,
                delta=delta,
                low=lo,
                high=hi,
                seed_weighted_low=jl,
                seed_weighted_high=jh,
                lower_sites=(by < 0).sum(),
                lower_seeds=(sd < 0).sum(),
                seed_min=sd.min(),
                seed_max=sd.max(),
            )
            if reference is not None:
                p = names.index(reference)
                ratio = -100 * reps / bs[:, epoch, p]
                gl, gh = np.percentile(ratio, [2.5, 97.5])
                result.update(gain=-100 * delta / means[epoch, p], gain_low=gl, gain_high=gh)
            diffs.append(result)

        for m in SIZES:

            def key(arm, m=m):
                return m + "_" + arm

            for arm, ref in [
                ("disjoint", "frozen"),
                ("prefix", "disjoint"),
                ("contemporary", "disjoint"),
                ("full", "disjoint"),
                ("full", "prefix"),
                ("full", "contemporary"),
            ]:
                stats("within", {key(arm): 1, key(ref): -1}, m, arm, ref, key(ref))
            stats(
                "interaction",
                {key("full"): 1, key("prefix"): -1, key("contemporary"): -1, key("disjoint"): 1},
                m,
                "full-prefix",
                "contemporary-disjoint",
            )
            for arm in ("frozen", *ARMS):
                for ref in ("lightgbm", "lear", "seasonal", "chronos3_large"):
                    if ref in names:
                        stats("reference", {key(arm): 1, ref: -1}, m, arm, ref, ref)
        for arm in ("frozen", *ARMS):
            stats(
                "scales",
                {"tiny_" + arm: 1, "mini_" + arm: -1},
                "tiny",
                arm,
                "mini_" + arm,
                "mini_" + arm,
            )

        # Pairwise reversal candidates, including unequal exposure across scales.
        scenarios = []
        for origin in ("disjoint", "prefix"):
            for arm in ("prefix", "contemporary", "full") if origin == "disjoint" else ("full",):
                before = ("tiny_" + origin, "mini_" + origin)
                scenarios.append(("both_scales", before, ("tiny_" + arm, "mini_" + arm)))
                scenarios.append(("tiny_only", before, ("tiny_" + arm, "mini_" + origin)))
                scenarios.append(("mini_only", before, ("tiny_" + origin, "mini_" + arm)))
                for m in SIZES:
                    for ref in ["lightgbm", "lear"]:
                        scenarios.append(
                            ("benchmark", (m + "_" + origin, ref), (m + "_" + arm, ref))
                        )
        pairs = list(
            dict.fromkeys(pair for _, before, after in scenarios for pair in (before, after))
        )
        matrix = np.array(
            [
                np.eye(len(names))[names.index(a)] - np.eye(len(names))[names.index(b)]
                for a, b in pairs
            ]
        ).T
        values = means[epoch] @ matrix
        sampled = bs[:, epoch] @ matrix
        variation = sampled.std(0)
        tmax = np.max(abs(sampled - values[None, :]) / variation.clip(min=1e-12), axis=1)
        critical = np.quantile(tmax, 0.95)
        low, high = np.percentile(sampled, [2.5, 97.5], axis=0)
        # Series and case reversal fractions are descriptive, without a significance claim.
        per_series = pooled[:, epoch] @ matrix
        per_case = x[:, :, epoch, :].mean(1) @ matrix
        per_seed = seed_means[:, epoch] @ matrix
        # Delete one whole evaluation group or date block at a time. The fitted
        # models remain fixed and every retained series receives equal weight.
        membership = d["g"][np.unique(s)]
        omit_group = np.stack(
            [per_series[membership != group].mean(0) for group in np.unique(membership)]
        )
        period = (day - day.min()) // block
        cells = np.zeros((period.max() + 1, len(site), len(pairs)))
        counts = np.zeros(cells.shape[:2])
        np.add.at(cells, (period, j), per_case)
        np.add.at(counts, (period, j), 1)
        other_counts = counts.sum(0) - counts
        assert (other_counts > 0).all()
        omit_period = ((cells.sum(0) - cells) / other_counts[:, :, None]).mean(1)
        for kind, before, after in scenarios:
            old, new = pairs.index(before), pairs.index(after)
            changed = values[old] * values[new] < 0
            supported = changed and low[old] * high[old] > 0 and low[new] * high[new] > 0
            simultaneous = changed and np.all(
                abs(values[[old, new]]) > critical * variation[[old, new]]
            )

            def measure(a, old=old, new=new):
                return float(np.mean(a[:, old] * a[:, new] < 0))

            lo, hi = np.percentile(sampled[:, new] - sampled[:, old], [2.5, 97.5])
            flips.append(
                dict(
                    **info,
                    kind=kind,
                    before_left=before[0],
                    before_right=before[1],
                    after_left=after[0],
                    after_right=after[1],
                    before=values[old],
                    before_low=low[old],
                    before_high=high[old],
                    after=values[new],
                    after_low=low[new],
                    after_high=high[new],
                    movement=values[new] - values[old],
                    movement_low=lo,
                    movement_high=hi,
                    changed=changed,
                    supported=supported,
                    simultaneous=simultaneous,
                    bootstrap_flip=measure(sampled),
                    series_fraction=measure(per_series),
                    case_fraction=measure(per_case),
                    seed_fraction=measure(per_seed),
                    leave_one_group_fraction=measure(omit_group),
                    leave_one_block_fraction=measure(omit_period),
                    after_leave_one_group_min=omit_group[:, new].min(),
                    after_leave_one_group_max=omit_group[:, new].max(),
                    after_leave_one_block_min=omit_period[:, new].min(),
                    after_leave_one_block_max=omit_period[:, new].max(),
                )
            )
    return dict(means=rows, deltas=diffs, flips=flips, seeds=byseed)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    output = {}
    for src in args.sources:
        d = read(src)
        scores = matched(src, d, args.seeds)
        all_cases = np.ones(len(d["j"]), bool)
        subsets = [("all", all_cases, 14)]
        if not args.short:
            subsets.append(("all", all_cases, 28))
            if src == "sense":
                subsets.append(("multi", d["sib"][d["j"]], 14))
                observed = np.isfinite(
                    d["x"][d["j"][:, None], d["origin"][:, None] + np.arange(-336, 0)]
                )
                clean = (observed.sum(1) >= 269) & observed[:, -48:].any(1)
                subsets.append(("postmask", clean, 14))
        for label, mask, block in subsets:
            results = compare(src, d, scores, args.seeds, mask, label, block)
            for k, rows in results.items():
                output.setdefault(k, []).extend(rows)
    for k, rows in output.items():
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / (args.prefix + k + ".csv"), index=False)
        short = tab[tab["sample"].eq("all") & tab.block.eq(14)]
        if k == "means":
            print(
                short.pivot(index="name", columns=["source", "dose"], values="mean")
                .round(4)
                .to_string()
            )
        if k == "flips":
            print(short.groupby(["source", "dose"])[["changed", "supported", "simultaneous"]].sum())


if __name__ == "__main__":
    main()
