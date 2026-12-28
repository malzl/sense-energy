"""Audit fold membership, pool record-level losses, and compare update policies.

Only one checkpoint per (model, dataset, loss schedule, rate profile, fold)
is scored in the later period. The inference here is conditional on those fits.
"""

import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import update_grid as grid
from application import weights


def metadata(src):
    _, _, j, group, dates = grid.ordered(src)
    _, jj, _, later_group, later_day = grid.later(src)
    assert dates.max() * 48 + 47 < later_day.min() * 48 - 351
    assert (dates[:, 1] - dates[:, 0] == 14).all()
    for site in np.unique(j):
        assert np.diff(np.sort(dates[j == site].ravel())).min(initial=9) >= 9
    assert len(set(zip(jj, later_day, strict=True))) == len(jj)
    _, _, folds, a, b, _, _ = grid.splits(src)
    return SimpleNamespace(
        g=group.repeat(2),
        d=dates.ravel(),
        fg=later_group,
        fd=later_day,
        plans=[grid.training_plan(folds, i, a, b)[0] for i in range(5)],
        masks=[grid.masks(folds, i) for i in range(5)],
    )


def pct(x):
    """Percentage reduction of the ratio of pooled losses, never a mean of ratios."""
    return 100 * (1 - x[..., 1] / x[..., 0])


def pooling(scores, mask, n):
    # First pool fits within each occurrence of a target. A target has unit weight.
    assert (mask.sum(0) == n).all()
    return np.einsum("ft,f...td->...td", mask, scores, optimize=True) / n


def earlier(train, held, g, d):
    assert train.shape == held.shape
    x = np.concatenate([train, held], axis=-1)
    n = x.shape[-2]
    avg = x.mean(-2)
    draws = weights(g, d, np.moveaxis(x, -2, 0).reshape(n, -1)).reshape(3999, *avg.shape)
    out = {}
    for i, stage in enumerate(["train", "held"]):
        a, b = 2 * i, 2 * i + 1
        out[stage + "_early"] = avg[..., a]
        out[stage + "_midnight"] = avg[..., b]
        out[stage] = pct(avg[..., a : b + 1])
        out[stage + "_lo"], out[stage + "_hi"] = np.percentile(
            pct(draws[..., a : b + 1]), [2.5, 97.5], axis=0
        )
    out["gap"] = out["held"] - out["train"]
    delta = pct(draws[..., 2:]) - pct(draws[..., :2])
    out["gap_lo"], out["gap_hi"] = np.percentile(delta, [2.5, 97.5], axis=0)
    out["reversal"] = out["held"] * out["train"] < 0
    return out, delta


def validation(cr, mask, model, choice):
    v = cr[:, :, mask, :].mean((-1, -2))
    if model in ("linear", "patch"):
        v[:, 0] = np.inf
    assert np.isfinite(v[choice])
    # The choice was made before saving the float32 score arrays.
    np.testing.assert_allclose(v[choice], np.nanmin(v), rtol=2e-7, atol=1.0e-7)
    return v[choice]


def verify(files, key, meta):
    chosen = []
    fixed = []
    labels = []
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as z:
            assert all(str(z[k]) == v for k, v in key.items())
            assert (
                z["fold"] == i and z["n_targets"] == len(meta.g) and z["n_future"] == len(meta.fg)
            )
            assert tuple(z["epochs"]) == grid.EPOCHS and tuple(z["rates"]) == grid.RATES
            for k, mask in zip(("train", "val", "test"), meta.masks[i], strict=True):
                assert np.array_equal(z[k], mask)
            plan = meta.plans[i][key["schedule"]]
            assert z["steps"] == (plan.shape[1] + 127) // 128
            assert z["early"] == (plan == 336).mean() and z["late"] == (plan == 351).mean()
            best = tuple(z["best"])
            k, e = best
            cr = z["cr"].astype(float)
            assert cr.shape == (len(grid.RATES), len(grid.EPOCHS), len(meta.g), 2)
            np.testing.assert_array_equal(cr[:, 0], np.broadcast_to(cr[0, 0], cr[:, 0].shape))
            finite = np.isfinite(cr).all(axis=(2, 3))
            assert (finite | np.isnan(cr).all(axis=(2, 3))).all()
            assert np.all(np.diff(finite.astype(int), axis=1) <= 0)
            assert (cr[finite] >= -1.0e-3).all()
            v = validation(cr, z["val"], key["model"], best)
            future = z["future"].astype(float)
            assert future.shape == (len(meta.fg), 2) and np.isfinite(future).all()
            assert (future >= -1.0e-3).all()
            fixed.append(cr)
            chosen.append((cr[best], future))
            labels.append(
                dict(
                    **key,
                    fold=i,
                    validation=v,
                    rate=10.0 ** (-grid.RATES[k]) if e else 0.0,
                    epoch=grid.EPOCHS[e],
                    steps=int(z["steps"]) * grid.EPOCHS[e],
                    train_records=int(z["train"].sum()),
                    validation_records=int(z["val"].sum()),
                    held_records=int(z["test"].sum()),
                    n_invalid=int((~finite).sum()),
                )
            )
    cr = np.stack(fixed)
    for x in cr[:, 0, 0]:
        np.testing.assert_allclose(x, cr[0, 0, 0], atol=1e-5, rtol=1e-5)
    return cr, chosen, labels


def aggregate_fixed(cr, key, meta):
    tr, va, te = (np.stack(x) for x in zip(*meta.masks, strict=True))
    valid = np.isfinite(cr).all((-1, -2)).sum(0)
    arr = np.nan_to_num(cr)
    train = pooling(arr, tr, 3)
    held = pooling(arr, te, 1)
    # A missing fold makes the candidate unavailable. Never average a subset of folds.
    ok = valid == 5
    assert ok[:, 0].all()
    measures, _ = earlier(train[ok], held[ok], meta.g, meta.d)
    val = pooling(arr, va, 1).mean((-1, -2))
    lookup = {tuple(idx): p for p, idx in enumerate(np.argwhere(ok))}
    rows = []
    for k, r in enumerate(grid.RATES):
        for j, ep in enumerate(grid.EPOCHS):
            if j == 0 and k > 0:
                continue
            row = dict(**key, rate=10.0 ** (-r) if j else 0.0, epoch=ep, folds=int(valid[k, j]))
            if ok[k, j]:
                row.update({name: a[lookup[k, j]] for name, a in measures.items()})
                row.update(validation=val[k, j])
            if not j:
                assert abs(row["gap"]) < 1.0e-5
            rows.append(row)
    return rows


def aggregate_selected(chosen, key, meta, labels):
    tr, va, te = (np.stack(x) for x in zip(*meta.masks, strict=True))
    raw, future = (np.stack(x) for x in zip(*chosen, strict=True))
    tr_loss, te_loss = pooling(raw, tr, 3), pooling(raw, te, 1)
    m, draw = earlier(tr_loss, te_loss, meta.g, meta.d)
    later = future.mean(0)
    means = later.mean(0)
    future_draw = pct(weights(meta.fg, meta.fd, later))
    lo, hi = np.percentile(future_draw, [2.5, 97.5])
    row = dict(
        **key,
        **m,
        later_early=means[0],
        later_midnight=means[1],
        later=pct(means),
        later_lo=lo,
        later_hi=hi,
        later_reversal=m["train"] * pct(means) < 0,
        validation=pooling(raw, va, 1).mean(),
        targets=tr.shape[1],
        later_targets=len(later),
        unchanged=sum(selection["epoch"] == 0 for selection in labels),
        epochs="/".join(str(selection["epoch"]) for selection in labels),
    )
    return row, draw, future_draw


def contrast(a, b, key):
    row = {**key, "first": a[0]["schedule"], "second": b[0]["schedule"]}
    for m, i in [("gap", 1), ("later", 2)]:
        row[m + "_diff"] = a[0][m] - b[0][m]
        # weights() draws matching group and calendar weights in each call.
        row[m + "_diff_lo"], row[m + "_diff_hi"] = np.percentile(a[i] - b[i], [2.5, 97.5])
    return row


def run(partial=False, sources=grid.SOURCES):
    fixed, selected, fold_rows, contrasts, choices, optima = [], [], [], [], [], []
    missing = []
    for src in sources:
        meta = metadata(src)
        for model in grid.MODELS:
            best = [None] * 5
            initial = None
            complete = True
            for decay in grid.DECAYS:
                results = {}
                for schedule in grid.SCHEDULES:
                    key = dict(model=model, src=src, decay=decay, schedule=schedule)
                    files = [grid.pathof(model, src, i, schedule, decay) for i in range(5)]
                    if not all(p.is_file() for p in files):
                        complete = False
                        missing.extend(p.name for p in files if not p.is_file())
                        continue
                    cr, chosen, labels = verify(files, key, meta)
                    if initial is None:
                        initial = cr[0, 0, 0].copy()
                    np.testing.assert_allclose(cr[0, 0, 0], initial, atol=1.0e-5, rtol=1.0e-5)
                    fixed.extend(aggregate_fixed(cr, key, meta))
                    fold_rows.extend(labels)
                    r = aggregate_selected(chosen, key, meta, labels)
                    results[schedule] = r
                    selected.append(r[0])
                    for i, (selection, c) in enumerate(zip(labels, chosen, strict=True)):
                        if best[i] is None or selection["validation"] < best[i][0]["validation"]:
                            best[i] = (selection, c)
                for a, b in [
                    ("early", "sampled"),
                    ("all_leads", "sampled"),
                    ("early", "all_leads"),
                    ("early", "late"),
                    ("mix70", "varied"),
                    ("mix70", "balanced"),
                ]:
                    if a in results and b in results:
                        contrasts.append(
                            contrast(
                                results[a], results[b], dict(model=model, src=src, decay=decay)
                            )
                        )
            if complete:
                labels, chosen = zip(*best, strict=True)
                choices.extend(labels)
                optima.append(
                    aggregate_selected(chosen, dict(model=model, src=src), meta, labels)[0]
                )
    if not partial and missing:
        raise RuntimeError(f"{len(missing)} fold files missing, e.g. {missing[0]}")
    if not selected:
        raise RuntimeError("No complete fivefold comparisons")
    out = grid.OUT / ("interim" if partial else "tables")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("fixed", fixed),
        ("selected", selected),
        ("folds", fold_rows),
        ("contrasts", contrasts),
        ("choices", choices),
        ("optima", optima),
    ]:
        df = pd.DataFrame(rows)
        if len(df):
            dest = out / f"grid_{name}.csv"
            tmp = dest.with_suffix(".partial")
            df.to_csv(tmp, index=False, float_format="%.10g")
            tmp.replace(dest)
            print(name, len(df), flush=True)
    print("Incomplete fold files", len(missing))
    print("Nonfinite fold checkpoints", sum(x["n_invalid"] for x in fold_rows))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--partial", action="store_true", help="Save only complete five-fold groups to interim/"
    )
    ap.add_argument("--sources", nargs="+", choices=grid.SOURCES, default=list(grid.SOURCES))
    args = ap.parse_args()
    run(args.partial, args.sources)
