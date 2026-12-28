"""One decomposition in loss units, with the original denominators shown separately."""

from transfer import OUT, ft, np
from estimates import boot, band
import issue_summary as primary
import pandas as pd
from scipy.stats import spearmanr
from itertools import permutations


def endpoints(a):
    return a[:, :, [1, -1] if a.shape[2] == 17 else [0, -1]]


def agreement(t, h):
    return 100 * ((t[:, :, 0] > t[:, :, 1]) == (h[:, :, 0] > h[:, :, 1]))


def targets(src, model):
    _, _, _, group, day = ft.ordered(src)
    _, _, _, gf, df = ft.later(src)
    meta = (group.repeat(2), day.ravel())
    n, nf = len(meta[0]), len(gf)
    orders = {}
    data = {
        a: primary.collect(ft.OUT.parent, src, model, a, n, nf, orders)[0] for a in primary.ARMS
    }
    stats = []
    curves = []
    corr = []

    def record(method, metric, x):
        stats.append([src, model, method, metric, *band(x)])

    def totals(v, meta2):
        return boot(v, meta2).T

    t, h, l = data["incumbent"]
    star = data["midnight"]
    er, mr = totals(endpoints(t), meta)
    ew, mw = totals(endpoints(h), meta)
    ms = totals(endpoints(star[1]), meta)[1]
    el, ml = totals(endpoints(l), (gf, df))
    ms_l = totals(endpoints(star[2]), (gf, df))[1]
    for phase, x, y, z in [("withheld", ew, mw, ms), ("later", el, ml, ms_l)]:
        terms = {
            "early": x,
            "update": y,
            "midnight": z,
            "combined": x - z,
            "retrain": y - z,
            "existing": x - y,
        }
        if phase == "withheld":
            terms.update(reuse=(x - er) - (y - mr), reported=er - mr)
            np.testing.assert_allclose(
                terms["combined"] - terms["retrain"] - terms["reuse"], terms["reported"], atol=2e-12
            )
        for k, q in terms.items():
            record(phase, k, q)
            if k not in ("early", "update", "midnight"):
                record(phase, k + "_pct", q * 100 / x)
    for arm, (tr, ho, la) in data.items():
        a, b = totals(endpoints(tr), meta)
        c, d = totals(endpoints(ho), meta)
        e, m = totals(endpoints(la), (gf, df))
        for key, z in {
            "agreement": totals(agreement(endpoints(tr), endpoints(ho))[:, :, None], meta)[0],
            "gap": 100 * (b / a - d / c),
            "early_change": 100 * (e / el - 1),
            "mid_change": 100 * (m / ms_l - 1),
        }.items():
            record(arm, key, z)
        if la.shape[-1] == 17:
            for k, values in enumerate(totals(la, (gf, df))):
                curves.append([src, model, arm, k - 1, *band(values)])
    gain = h - t
    decline = gain[:, :, 1] - gain[:, :, -1]
    benefit = h[:, :, 1] - h[:, :, -1]
    for i, j in [(i, i) for i in range(4)] + list(permutations(range(4), 2)):
        x = decline[i]
        y = benefit[j]
        corr.append(
            [
                src,
                model,
                i,
                j,
                "same" if i == j else "different",
                np.corrcoef(x, y)[0, 1],
                spearmanr(x, y).statistic,
            ]
        )
    folder = OUT / "substitution"
    if all((folder / f"{src}_{model}_{r}_{i}.npz").exists() for r in range(4) for i in range(5)):
        arms = {"real": (t, h)}
        checkpoints = []
        for key in ("repeat", "mask", "cr") if model == "bolt" else ("repeat", "mask"):
            train = []
            held = []
            future = []
            for r in range(4):
                tr = ho = la = 0
                for i in range(5):
                    with np.load(folder / f"{src}_{model}_{r}_{i}.npz") as f:
                        a, b, c, _ = ft.design(n // 2, r, i)
                        assert np.array_equal(a, f["train"]) and np.array_equal(c, f["test"])
                        vals = f[key]
                        tr += vals * a.repeat(2)[:, None] / 3
                        ho += vals * c.repeat(2)[:, None]
                        if key == "cr":
                            la += f["future"].astype(float) / 5
                            checkpoints.append((int(f["owner"]), int(f["at"])))
                train.append(tr)
                held.append(ho)
                future.append(la)
            arms[key] = (np.array(train), np.array(held))
        if "cr" in arms:
            x, y = totals(arms["cr"][0], meta)
            u, v = totals(arms["cr"][1], meta)
            early, mid = totals(np.array(future), (gf, df))
            for k, z in dict(
                gap=100 * (y / x - v / u),
                held=100 * (1 - v / u),
                train=100 * (1 - y / x),
                later=100 * (1 - mid / early),
                retrain=100 * (mid - ms_l) / early,
                change_retrain=100 * ((mid - ms_l) / early - (ml - ms_l) / el),
                changed_early=100 * (early / el - 1),
                changed_mid=100 * (mid / ml - 1),
                combined=100 * (1 - ms_l / early),
                change_update=100 * (ml / el - mid / early),
                change_gap=100 * ((y / x - v / u) - (mr / er - mw / ew)),
                early=early,
                mid=mid,
            ).items():
                record("owner", k, z)
            print(
                src,
                model,
                "selection changes",
                sum(y != z for y, z in checkpoints),
                "of",
                len(checkpoints),
                flush=True,
            )
        for key in ["real", "repeat", "mask"]:
            tr, ho = arms[key]
            xx = totals(ho - tr, meta)
            np.testing.assert_allclose(xx[1], ew - er, atol=1.0e-5)
            if key == "real":
                base = xx
            for k, z in enumerate(xx):
                for name, p in [("gain", z), ("decay", xx[1] - z), ("difference", z - base[k])]:
                    if p is not None:
                        curves.append([src, model, key + "_" + name, k - 1, *band(p)])
            for name, w in [("withheld", ho), ("included", tr)]:
                q = totals(w, meta)
                for k, v in enumerate(q):
                    curves.append(
                        [src, model, key + "_" + name, k - 1, *band(100 * (1 - v / q[1]))]
                    )
    return stats, curves, corr


def main():
    stats = []
    curves = []
    corr = []
    for src in ("sense", "uci"):
        for m in ["bolt", "c2"]:
            st, cu, cc = targets(src, m)
            stats += st
            curves += cu
            corr += cc
    for name, x, keys in [
        ("decomposition", stats, "source model method metric value lo hi min_run max_run"),
        ("curves", curves, "source model arm extra value lo hi min_run max_run"),
        ("association", corr, "source model first second fits pearson spearman"),
    ]:
        pd.DataFrame(x, columns=keys.split()).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
