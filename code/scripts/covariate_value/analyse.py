"""Read completed scores. A positive value means the covariate reduced scaled CRPS.
Uncertainty is conditional on the fitted models and their sampled assignments.
"""

import numpy as np
import pandas as pd
from data import OUT
from scipy.stats import rankdata

NAMES = {
    "sparse": {
        "1": "issued temperature",
        "6": "weekday",
        "2": "synthetic temperature",
        "4": "temperature 28 days earlier",
    },
    "epf": {
        "1": "load forecast",
        "6": "second power forecast",
        "2": "synthetic load",
        "4": "load 28 days earlier",
    },
    "store": {
        "1": "promotion",
        "6": "school holiday",
        "2": "synthetic promotion",
        "4": "promotion 28 days earlier",
    },
}
NAMES["dense"] = NAMES["sparse"]
SPLIT = ["training", "excluded", "later"]


def get(path):
    with np.load(path) as a:
        return dict(a)


def paired(a, b):
    for k in ("day", "group", "site", "fold", "seed", "ctx"):
        np.testing.assert_array_equal(a[k], b[k])


def gain(without, with_):
    return 100 * (
        1 - np.mean(with_, axis=0, dtype=np.float64) / np.mean(without, axis=0, dtype=np.float64)
    )


def bootstrap(ds, d, select, a, b, B=1999, days=14):
    # Joint resampling of independent higher-level units and date blocks.
    # EPF: condition on five named markets and use their actual calendar dates.
    group = d["group"][select]
    day = d["day"][select]
    if ds == "epf":
        day = (
            day
            + np.array(
                ["2011-01-09", "2012-01-09", "2011-01-09", "2013-01-01", "2013-01-01"],
                dtype="datetime64[D]",
            ).astype(int)[group]
        )
    block = day // days
    if ds == "store":
        block = (day - 462) // 48
    _, ig = np.unique(group, return_inverse=True)
    _, it = np.unique(block, return_inverse=True)
    ng, nt = ig.max() + 1, it.max() + 1

    def sums(u):
        return np.bincount(ig * nt + it, weights=u[select], minlength=ng * nt).reshape(ng, nt)

    sums0 = sums(a)
    sums1 = sums(b)
    rng = np.random.default_rng(1087443)
    v = []
    for start in range(0, B, 128):
        k = min(128, B - start)
        wg = rng.multinomial(ng, np.ones(ng) / ng, k) if ds != "epf" else np.ones((k, ng))
        wt = rng.multinomial(nt, np.ones(nt) / nt, k)
        v.extend(100 * (1 - ((wg @ sums1) * wt).sum(1) / ((wg @ sums0) * wt).sum(1)))
    return np.percentile(v, [2.5, 97.5])


def estimates(infile, intervals=False):
    a = infile.stem.split("_")
    ds, seed, family, recipe = a[:4]
    if recipe == "direct" or family == "c2pair":
        chars, kind, epoch, lr, budget = a[4:]
        if kind not in ("1" * len(chars), "zero"):
            return [], []
        if kind == "zero":
            recipe = "zero"

        def other(x):
            return infile.with_name(infile.name.replace("_" + kind + "_", "_" + x + "_"))
    else:
        if a[-1] != "12":
            return [], []
        chars = a[-1]
        epoch = lr = budget = "na"

        def other(x):
            return infile.with_name(infile.name.replace("_12.npz", "_" + x + ".npz"))

    meta = dict(
        dataset=ds,
        seed=int(seed),
        family=family,
        schedule=recipe,
        channels=chars,
        epoch=epoch,
        lr=lr,
        budget=budget,
    )
    d = get(infile)
    mask = None
    if (recipe == "direct" or family == "c2pair") and other("mask").exists():
        mask = get(other("mask"))
        paired(d, mask)
    each = None
    if family == "ttm" and other("each").exists():
        each = get(other("each"))
        paired(d, each)
        if mask is not None:
            np.testing.assert_array_equal(each["mask"][0], mask["mask"])
    rows = []
    mat = []
    for j, c in enumerate(chars):
        name = NAMES[ds][c]
        absent = chars.replace(c, "")
        refit = None
        if recipe != "zero":
            refpath = (
                other("".join("1" if t != c else "0" for t in chars))
                if (recipe == "direct" or family == "c2pair")
                else other(absent)
            )
            if refpath.exists():
                refit = get(refpath)
                paired(d, refit)
        for f, split in enumerate(SPLIT):
            idx = d["fold"] == f

            def add(measure, A, B, ci=True, *, f=f, idx=idx, name=name, c=c, split=split):
                lo = hi = np.nan
                if intervals and ci and f == 2:
                    lo, hi = bootstrap(ds, d, idx, A, B)
                rows.append(
                    dict(
                        **meta,
                        covariate=name,
                        channel=c,
                        sample=split,
                        method=measure,
                        n=int(idx.sum()),
                        with_score=np.mean(B[idx], dtype="d"),
                        without_score=np.mean(A[idx], dtype="d"),
                        gain=gain(A[idx], B[idx]),
                        lo=lo,
                        hi=hi,
                    )
                )

            L = d["c" + chars]
            add("remove", d["c" + absent], L)
            if refit is not None:
                add("refit", refit["c" + absent], L)
            if each is not None:
                add("new masks", each["c" + absent], each["c" + chars], False)
            if mask is not None:
                A = mask["c" + absent]
                B = mask["c" + chars]
                add("random input", A, B, False)
                if f == 0:
                    m = mask["mask"][:, j]
                    actual = np.stack([A[idx], B[idx]], 1)
                    cell = np.array([actual[m == v].mean(0, dtype="d") for v in [False, True]])
                    mat.append(
                        dict(
                            **meta,
                            covariate=name,
                            channel=c,
                            off_off=cell[0, 0],
                            off_on=cell[0, 1],
                            on_off=cell[1, 0],
                            on_on=cell[1, 1],
                            freq=m.mean(),
                            off=gain(actual[~m, 0], actual[~m, 1]),
                            on=gain(actual[m, 0], actual[m, 1]),
                            balanced=gain(cell[:, 0], cell[:, 1]),
                        )
                    )
            if c == "2":
                for repl, rname in [("3", "new phases"), ("7", "fresh draw"), ("5", "zero")]:
                    col = "c" + chars.replace(c, repl)
                    if col in d:
                        add(rname, d[col], L, False)
                        add("remove after " + rname, d["c" + absent], d[col], False)
            elif c == "1" and "4" not in chars and "c" + chars.replace(c, "4") in d:
                add("lag 28", d["c" + chars.replace(c, "4")], L, False)
    return rows, mat


def rankings(df, matrix):
    rows = []
    for key, g in df[(df.schedule == "direct") | (df.family == "c2pair")].groupby(
        ["dataset", "family", "schedule", "seed", "channels", "epoch", "lr", "budget"]
    ):
        ds, family, schedule, seed, chars, ep, lr, bud = key
        if g.query('sample=="later" and method=="refit"').shape[0] != len(chars):
            continue

        def values(method, sample, g=g, chars=chars):
            h = g[(g.method == method) & (g["sample"] == sample)]
            return h.set_index("channel", verify_integrity=True).gain.loc[list(chars)].to_numpy()

        target = values("refit", "later")
        naive = values("remove", "training")
        holdout = values("remove", "later")
        valid = values("remove", "excluded")
        mm = matrix[
            (matrix.dataset == ds)
            & (matrix.family == family)
            & (matrix.schedule == schedule)
            & (matrix.seed == seed)
            & (matrix.channels == chars)
            & (matrix.epoch == ep)
            & (matrix.lr == lr)
            & (matrix.budget == bud)
        ]
        if len(mm) != len(chars):
            continue
        bal = mm.set_index("channel").balanced.loc[list(chars)].to_numpy()
        methods = [
            ("training", naive),
            ("half training estimate", 0.5 * naive),
            ("later", holdout),
            ("excluded", valid),
            ("balanced", bal),
            ("random subset on exclusions", values("random input", "excluded")),
            ("no value", np.zeros(len(chars))),
        ]
        if (g.method == "new masks").any():
            methods.append(("new masks", values("new masks", "training")))
            methods.append(("new masks on exclusions", values("new masks", "excluded")))
        for method, v in methods:
            j = chars.index("2")
            k = chars.index("1")
            rows.append(
                dict(
                    dataset=ds,
                    family=family,
                    schedule=schedule,
                    seed=seed,
                    channels=chars,
                    epoch=ep,
                    lr=lr,
                    budget=bud,
                    method=method,
                    rho=np.corrcoef(rankdata(target), rankdata(v))[0, 1]
                    if np.ptp(v) > 0
                    else np.nan,
                    mae=np.abs(target - v).mean(),
                    correct_best=int(v.argmax() == target.argmax()) if np.ptp(v) > 0 else np.nan,
                    loss=target.max() - target[v.argmax()] if np.ptp(v) > 0 else np.nan,
                    best=chars[v.argmax()] if np.ptp(v) > 0 else "-",
                    true_best=chars[target.argmax()],
                    fake_est=v[j],
                    real_est=v[k],
                    fake_refit=target[j],
                    real_refit=target[k],
                    reversal=bool(v[j] > v[k] and target[k] > target[j]),
                    all_order="".join(chars[j] for j in np.argsort(-v)),
                    true_order="".join(chars[j] for j in np.argsort(-target)),
                )
            )
    return pd.DataFrame(rows)


def run(intervals=False):
    rows = []
    matrix = []
    for path in sorted(OUT.glob("*.npz")):
        if ".partial." in path.name or path.stem.split("_")[0] not in NAMES:
            continue
        rs, ms = estimates(path, intervals)
        rows += rs
        matrix += ms
    df = pd.DataFrame(rows)
    m = pd.DataFrame(matrix)
    df.to_csv(OUT / "estimates.csv", index=False)
    m.to_csv(OUT / "mask_means.csv", index=False)
    if not m.empty:
        ranks = rankings(df, m)
        ranks.to_csv(OUT / "ranks.csv", index=False)
        if not ranks.empty:
            print(
                ranks.groupby(["dataset", "family", "epoch", "channels", "method"])[
                    ["rho", "mae", "correct_best", "loss"]
                ]
                .mean()
                .round(3)
            )
    return df, m


if __name__ == "__main__":
    import sys

    df, mat = run("--intervals" in sys.argv)
    cols = ["dataset", "family", "schedule", "epoch", "channel"]
    print(
        df.query("method in ['remove','refit'] and channel in ['1','2']")
        .pivot_table(index=cols, columns=["method", "sample"], values="gain")
        .round(3)
        .to_string()
    )
