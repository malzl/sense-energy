"""Paired forecasts at successive issue times. Only aggregate statistics leave this script."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import forecast_transfer as ft
from comparison_checks import repeat_draws, N

ARMS = ("incumbent", "midnight", "uniform", "native")
TIMES = np.arange(335, 352)
COUNTS = np.random.default_rng(20261221).multinomial(4, [0.25] * 4, size=N)


def collect(root, src, model, arm, n, nf, orders):
    folder = (
        "issue_c2_exact"
        if model == "c2"
        else "issue_weather"
        if src == "noaa"
        else ("issue_bolt" if arm == "uniform" else "forecast_transfer")
    )
    batch = 256 if model == "c2" else 32
    times = (
        np.array([336, 351])
        if folder == "forecast_transfer" and arm == "native"
        else TIMES
    )
    fit, held, later, stops = [], [], [], []
    for rep in range(4):
        a, b, c = (
            np.zeros((n, len(times))),
            np.zeros((n, len(times))),
            np.zeros((nf, len(times))),
        )
        it, ih = np.zeros(n), np.zeros(n)
        for i in range(5):
            train, val, test, seed = ft.design(n // 2, rep, i)
            name = f"{src}-r{rep}-f{i}-{arm}.npz"
            with np.load(root / folder / "folds" / name, allow_pickle=False) as f:
                for k, v in dict(
                    train=train,
                    val=val,
                    test=test,
                    seed=seed,
                    times=times,
                    rep=rep,
                    fold=i,
                    src=src,
                    arm=arm,
                ).items():
                    np.testing.assert_array_equal(f[k], v)
                assert orders.setdefault((rep, i), str(f["order"])) == str(f["order"])
                assert f["trace"].shape == (11,) and np.isfinite(f["trace"]).all()
                at = int(f["at"])
                assert at == 100 * f["trace"].argmin()
                used = f["used"]
                assert used.sum() == at * batch
                if arm == "native":
                    assert not used[337:].any()
                    if model == "c2":
                        assert not used[:63].any()
                elif arm == "uniform":
                    assert not used[:335].any()
                else:
                    assert used[ft.POSITION[arm]] == at * batch
                stops.append(at)
                cr, fc = f["cr"].astype(float), f["future"].astype(float)
                assert cr.shape == a.shape and fc.shape == c.shape
                assert np.isfinite(cr).all() and np.isfinite(fc).all()
                np.testing.assert_allclose(
                    cr[val.repeat(2)][:, np.isin(times, [336, 351])].mean(),
                    f["trace"].min(),
                    atol=3e-6,
                    rtol=3e-6,
                )
                if folder == "issue_bolt":
                    with np.load(root / "forecast_transfer" / "folds" / name) as ref:
                        assert at == ref["at"]
                        for key, arr in [("cr", cr), ("future", fc)]:
                            np.testing.assert_allclose(
                                arr[:, [1, -1]], ref[key], atol=3.0e-6, rtol=3.0e-6
                            )
                t, h = train.repeat(2), test.repeat(2)
                it += t
                ih += h
                a[t] += cr[t] / 3
                b[h] += cr[h]
                c += fc / 5
        assert np.all(it == 3) and np.all(ih == 1)
        fit.append(a)
        held.append(b)
        later.append(c)
    return (np.stack(fit), np.stack(held), np.stack(later)), np.array(stops)


def estimators(x, groups, days):
    draws = repeat_draws(x, groups, days, COUNTS)
    return np.vstack((draws[:1], x.mean(1), draws[1 + N :]))


def statistic(z):
    assert len(z) == N + 5 and np.isfinite(z).all()
    lo, hi = np.percentile(z[5:], [2.5, 97.5])
    return dict(mean=z[0], minimum=z[1:5].min(), maximum=z[1:5].max(), lo=lo, hi=hi)


def gain(a, b):
    return 100 * (a - b) / a


def summary(root, src, model):
    if src == "noaa":
        from issue_weather import episodes

        old, future = episodes()
    else:
        old, future = ft.ordered(src), ft.later(src)
    _, _, _, group, day = old
    _, indices, _, gf, df = future
    g, d = group.repeat(2), day.ravel()
    assert (
        d.max() * (24 if src == "noaa" else 48) + 47
        < df.min() * (24 if src == "noaa" else 48) - 351
    )
    orders, sets, rows, choices, per_series = {}, {}, [], [], {}

    def record(arm, key, z):
        z = z[:, None] if z.ndim == 1 else z
        assert z.shape[1] in (1, 2, 17)
        xs = {1: [15], 2: [0, 15], 17: TIMES - 336}[z.shape[1]]
        # Simultaneous absolute deviations for the 15 additions, excluding the 16:00 diagnostic.
        q = (
            np.nan
            if z.shape[1] != 17
            else np.percentile(np.abs(z[5:, 2:] - z[0, 2:]).max(1), 95)
        )
        for j, k in enumerate(xs):
            r = statistic(z[:, j])
            rows.append(
                dict(
                    model=model,
                    src=src,
                    arm=arm,
                    metric=key,
                    extra=k,
                    **r,
                    band=q if k > 0 else np.nan,
                )
            )

    folder = (
        "issue_weather"
        if src == "noaa"
        else ("issue_c2_exact" if model == "c2" else "issue_bolt")
    )
    with np.load(root / folder / f"{src}-initial.npz") as f:
        np.testing.assert_array_equal(f["times"], TIMES)
        x = f["future"].astype(float)
        assert x.shape == (len(gf), 17)
    frozen = estimators(np.broadcast_to(x, (4, *x.shape)), gf, df)
    record("initial", "later_loss", frozen)
    record("initial", "later", gain(frozen[:, [1]], frozen))
    for arm in ARMS:
        (ta, wa, la), stops = collect(root, src, model, arm, len(g), len(gf), orders)
        t, w = np.split(estimators(np.concatenate([ta, wa], axis=2), g, d), 2, axis=1)
        l = estimators(la, gf, df)
        per_series[arm] = la.mean(0)
        e = 0 if l.shape[1] == 2 else 1
        sets[arm] = (t, w, l)
        for key, v in (("train", t), ("held", w), ("later", l)):
            record(arm, key + "_loss", v)
            record(arm, key, gain(v[:, [e]], v))
        r = w - t
        record(arm, "gain", r)
        record(arm, "gap", gain(w[:, [e]], w) - gain(t[:, [e]], t))
        record(arm, "lost", r[:, [e]] - r)
        np.testing.assert_allclose(
            (t[:, [e]] - t), (w[:, [e]] - w) - (r[:, [e]] - r), atol=1.0e-10
        )
        if arm == "incumbent":
            assert np.all(r[:, 1] > 0)
            record(arm, "retained", 100 * r / r[:, [1]])
            f = frozen - l
            record(arm, "fine_gain", f)
            record(arm, "fine_loss", f[:, [1]] - f)
            record(arm, "fine_percent", gain(frozen, l))
            np.testing.assert_allclose(
                l[:, [1]] - l,
                (frozen[:, [1]] - frozen) - (f[:, [1]] - f),
                atol=1e-10,
            )
        choices.append(
            dict(
                model=model,
                src=src,
                arm=arm,
                median=np.median(stops),
                lowest=stops.min(),
                highest=stops.max(),
                initial=(stops == 0).sum(),
            )
        )
    e = sets["incumbent"][2][:, 1]
    m = sets["incumbent"][2][:, -1]
    star = sets["midnight"][2][:, -1]
    for arm, (_, _, l) in sets.items():
        first = 0 if l.shape[1] == 2 else 1
        record(arm, "policy", gain(e, l[:, -1]))
        record(arm, "early_cost", -gain(e, l[:, first]))
        record(arm, "added", 100 * (m - l[:, -1]) / e)
        delta = per_series["incumbent"][:, 1] - per_series[arm][:, -1]
        wins = sum(delta[indices == j].mean() > 0 for j in np.unique(indices))
        next(c for c in choices if c["arm"] == arm).update(
            wins=wins, total=len(np.unique(indices))
        )
    if np.all(e - star > 0):
        record("incumbent", "captured", 100 * (e - m) / (e - star))
    record("uniform", "dedicated_vs_uniform", gain(sets["uniform"][2][:, -1], star))
    for target, idx in [("early", 0), ("late", -1)]:

        def loss(a):
            return sets[a][2][:, idx if idx == -1 else int(sets[a][2].shape[1] > 2)]

        record("native", "vs_uniform_" + target, gain(loss("uniform"), loss("native")))
        record(
            "native",
            "vs_time_specific_" + target,
            gain(loss("incumbent" if idx == 0 else "midnight"), loss("native")),
        )
        record(
            "native",
            "vs_pretrained_" + target,
            gain(frozen[:, 1 if idx == 0 else -1], loss("native")),
        )
    return rows, choices


def grid_shares(data):
    # Pool the raw means across the two learning rate schedules before division.
    z = data[data.model.isin(["bolt_tiny", "bolt_mini", "c2", "c2_lora", "ttm"])]
    ix = ["src", "model"]
    assert z.groupby(ix + ["schedule"]).size().eq(2).all()
    by = z.groupby(ix + ["schedule"]).mean(numeric_only=True)
    s = by.xs("early", level="schedule")
    den = s.held_early - s.train_early
    num = s.held_midnight - s.train_midnight
    total = s.later_early - by.xs("late", level="schedule").later_midnight
    update = s.later_early - s.later_midnight
    assert (den > 0).all() and (total > 0).all()
    return pd.DataFrame(
        dict(
            early_gain=den,
            midnight_gain=num,
            update=update,
            total=total,
            retained=100 * num / den,
            captured=100 * update / total,
        )
    ).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ft.OUT.parent)
    ap.add_argument("--model", choices=["bolt", "c2"], required=True)
    ap.add_argument(
        "--sources", nargs="+", choices=(*ft.SOURCES, "noaa"), default=list(ft.SOURCES)
    )
    ap.add_argument("--dest", type=Path, required=True)
    cfg = ap.parse_args()
    cfg.dest.mkdir(parents=True, exist_ok=True)
    for src in cfg.sources:
        assert src != "noaa" or cfg.model == "bolt"
        for out, name in zip(
            summary(cfg.root, src, cfg.model), ("values", "checks"), strict=True
        ):
            pd.DataFrame(out).to_csv(
                cfg.dest / f"{cfg.model}_{src}_{name}.csv",
                index=False,
                float_format="%.10g",
            )
        print("Checked", cfg.model, src, flush=True)
