"""Paired comparisons on four complete repetitions, clusters and 14-day blocks."""

import pandas as pd
from dual import ARMS, D, argparse, ft, np
from estimates import band, boot
from target_counts import ARMS as COVER
from target_counts import DOSES


def read_old(src, mode, model="bolt"):
    folder = (
        "issue_c2_exact"
        if model == "c2"
        else "issue_bolt"
        if mode == "uniform"
        else "forecast_transfer"
    )
    out = []
    for r in range(4):
        t = h = forward = 0
        for i in range(5):
            with np.load(ft.OUT.parent / folder / "folds" / f"{src}-r{r}-f{i}-{mode}.npz") as f:
                a, b, c, seed = ft.design(len(f["train"]), r, i)
                assert np.array_equal(a, f["train"]) and np.array_equal(c, f["test"])
                z = f["cr"].astype(float)
                cols = [1, 16] if z.shape[1] == 17 else [0, 1]
                t += z[:, cols] * a.repeat(2)[:, None] / 3
                h += z[:, cols] * c.repeat(2)[:, None]
                forward += f["future"][:, cols].astype(float) / 5
        out.append((t, h, forward))
    return [np.stack(col) for col in zip(*out, strict=True)]


def summarise(q):
    e, m, x, y = q.T
    re = x - e
    rm = y - m
    gap = re - rm
    v = x - y
    apparent = e - m
    rel = 100 * (m / e - y / x)
    assert np.all(e > 0) and np.all(x > 0)
    np.testing.assert_allclose(v - gap, apparent, atol=2e-10)
    np.testing.assert_allclose(rel, 100 * (gap - re * v / x) / e, atol=2e-10)
    assert np.array_equal((v > 0) & (gap > v), (v > 0) & (apparent < 0))
    out = dict(
        early_train=e,
        late_train=m,
        early_hold=x,
        late_hold=y,
        R_early=re,
        R_mid=rm,
        difference=gap,
        value=v,
        apparent=apparent,
        train=100 * apparent / e,
        held=100 * v / x,
        gap_pp=rel,
    )
    if band(re)[1] > 0 and np.all(re > 0):
        out["retained_pct"] = 100 * rm / re
        np.testing.assert_allclose(re * (1 - rm / re), gap, atol=2.0e-10)
    return out


def stats(src):
    _, _, _, group, day = ft.ordered(src)
    _, _, _, gf, df = ft.later(src)
    meta = group.repeat(2), day.ravel()
    late = gf, df
    return meta, late


def cols(rows, header, filename):
    if rows:
        pd.DataFrame(rows, columns=(header + " metric value lo hi min_run max_run").split()).to_csv(
            D / (filename + ".csv"), index=False
        )


def record(rows, prefix, metrics):
    for k, v in metrics.items():
        rows.append([*prefix, k, *band(v)])


def primary():
    res = []
    stops = []
    for src in ["sense", "uci"]:
        meta, late = stats(src)
        for model in ["bolt", "c2"]:
            store = {}
            for arm in ["incumbent", "midnight", "uniform", "native"]:
                tr, ho, forward = read_old(src, arm, model)
                store[arm] = boot(np.concatenate([tr, ho], axis=2), meta), boot(forward, late)
            store["specialists"] = [
                np.column_stack([x[:, 0::2], y[:, 1::2]])[
                    :, [0, 2, 1, 3] if x.shape[1] == 4 else [0, 1]
                ]
                for x, y in zip(store["incumbent"], store["midnight"], strict=True)
            ]
            if model == "bolt":
                for arm in ARMS:
                    z = []
                    fut = []
                    for r in range(4):
                        tr = ho = forward = 0
                        for i in range(5):
                            path = D / "fits" / f"{src}_{r}_{i}_{arm}.npz"
                            with np.load(path) as f:
                                a, b, c, s = ft.design(len(f["train"]), r, i)
                                assert (
                                    np.array_equal(a, f["train"])
                                    and np.array_equal(b, f["val"])
                                    and np.array_equal(c, f["test"])
                                    and s == f["seed"]
                                )
                                k = int(f["at"]) // 100
                                cr = f["cr"].astype(float)
                                assert k == np.argmin(f["trace"])
                                np.testing.assert_allclose(
                                    f["trace"], cr[:, b.repeat(2)].mean((1, 2)), atol=3.0e-6
                                )
                                count = f["per_day"]
                                assert count.sum() == 1600 * k and count.max() - count.min() <= 1
                                assert k == 0 or count.min() >= 1
                                stops.append([src, r, i, arm, k * 100, count.min(), count.max()])
                                cr = cr[[k, 10]].transpose(1, 0, 2)
                                tr += cr * a.repeat(2)[:, None, None] / 3
                                ho += cr * c.repeat(2)[:, None, None]
                                forward += f["future"].astype(float) / 5
                        z.append(np.concatenate([tr, ho], axis=2))
                        fut.append(forward)
                    hold = boot(np.stack(z).reshape(4, len(meta[0]), -1), meta)
                    store[arm] = (hold[:, :4], boot(np.stack(fut), late))
                    store[arm + "_1000"] = (hold[:, 4:], None)
            for name, (earlier, later) in store.items():
                m = summarise(earlier)
                if later is not None:
                    e, x = later.T
                    u, v = store["specialists"][1].T
                    m.update(
                        later_early=e,
                        later_mid=x,
                        later=100 * (1 - x / e),
                        early_cost=100 * (e / u - 1),
                        mid_cost=100 * (x / v - 1),
                    )
                if model == "bolt" and name in ("observed", "observed_1000"):
                    if later is not None:
                        for base in ("incumbent", "uniform", "specialists"):
                            before = summarise(store[base][0])
                            for key in ("difference", "gap_pp", "train", "held"):
                                m[key + "_minus_" + base] = m[key] - before[key]
                            u0, v0 = store[base][1].T
                            m["later_minus_" + base] = m["later"] - 100 * (1 - v0 / u0)
                            m["early_vs_" + base] = 100 * (later[:, 0] / u0 - 1)
                            m["late_vs_" + base] = 100 * (later[:, 1] / v0 - 1)
                    for alt in ("copied", "missing"):
                        other = summarise(store[name.replace("observed", alt)][0])
                        for key in ["difference", "gap_pp", "value", "apparent"]:
                            m[key + "_minus_" + alt] = m[key] - other[key]
                record(res, [src, model, name], m)
    cols(res, "source model arm", "paired")
    pd.DataFrame(
        stops, columns=["source", "repeat", "fold", "arm", "step", "minimum", "maximum"]
    ).to_csv(D / "steps.csv", index=False)


def coverage():
    records = []
    seen = []
    for src in ("sense", "uci"):
        meta, _ = stats(src)
        pooled = {}
        for arm in COVER:
            reps = []
            counts = []
            touch = []
            total = 0
            for r in range(4):
                t = h = 0
                for i in range(5):
                    with np.load(D / "coverage" / f"{src}_{arm}_{r}_{i}.npz") as f:
                        a, b, c, s = ft.design(len(f["train"]) // 2, r, i)
                        tr = a.repeat(2)
                        te = c.repeat(2)
                        assert (
                            np.array_equal(tr, f["train"])
                            and np.array_equal(te, f["test"])
                            and s == f["seed"]
                        )
                        assert np.array_equal(f["doses"], DOSES)
                        x = f["cr"].astype(float).transpose(1, 0, 2)
                        t += x * tr[:, None, None] / 3
                        h += x * te[:, None, None]
                        total += tr.sum()
                        counts.append(f["exposure"])
                        touch.append(f["touched"])
                reps.append(np.concatenate((t, h), axis=2))
            raw = np.stack(reps).reshape(4, len(meta[0]), -1)
            pooled[arm] = np.split(boot(raw, meta), len(DOSES), axis=1)
            doses = np.sum(counts, axis=0) / total
            frac = np.sum(touch, axis=0) / total
            if arm == "windows":
                obs = doses
            if arm == "window_fixed":
                np.testing.assert_equal(doses, obs)
            if arm not in ("windows", "window_fixed"):
                np.testing.assert_equal(doses, np.repeat(np.array(DOSES)[:, None], 48, axis=1))
            for k, d in enumerate(DOSES):
                seen.append([src, arm, d, doses[k, 0], doses[k].mean(), doses[k, -1], *frac[k]])
        for arm in COVER:
            for k, d in enumerate(DOSES):
                res = summarise(pooled[arm][k])
                if arm in ("assigned", "redraw", "alternate", "window_fixed"):
                    ref = summarise(pooled["windows" if arm == "window_fixed" else "fixed"][k])
                    for j in ("difference", "gap_pp", "R_early", "R_mid", "value"):
                        res[j + "_change"] = res[j] - ref[j]
                    if arm == "alternate":
                        ref = summarise(pooled["assigned"][k])
                        if k == 0:
                            np.testing.assert_allclose(
                                pooled[arm][k], pooled["assigned"][k], rtol=0, atol=0
                            )
                        res["vs_assigned"] = res["difference"] - ref["difference"]
                record(records, [src, arm, d], res)
    cols(records, "source arm dose", "dose")
    pd.DataFrame(
        seen,
        columns=[
            "source",
            "arm",
            "windows",
            "first",
            "mean",
            "last",
            "fraction_first",
            "fraction_last",
        ],
    ).to_csv(D / "occurrences.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["primary", "coverage"])
    args = ap.parse_args()
    globals()[args.stage]()
