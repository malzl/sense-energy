"""Evaluate update time, retraining and transfer. No individual forecasts are exported."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import forecast_transfer as ft
from application import weights


def check(src, arm, r, i, n, nf, compare):
    path = ft.files(src, r, i, arm)
    train, val, test, seed = ft.design(n // 2, r, i)
    with np.load(path, allow_pickle=False) as f:
        assert (f["src"], f["arm"], f["rep"], f["fold"]) == (src, arm, r, i)
        assert f["seed"] == seed
        for key, z in [
            ("train", train),
            ("val", val),
            ("test", test),
            ("times", ft.assessment(arm)),
        ]:
            np.testing.assert_array_equal(f[key], z)
        key = (src, r, i)
        assert compare.setdefault(key, str(f["order"])) == str(f["order"])
        cr = f["cr"].astype(float)
        future = f["future"].astype(float)
        assert cr.shape == (n, len(f["times"])) and future.shape == (
            nf,
            len(f["times"]),
        )
        assert np.isfinite(cr).all() and np.isfinite(future).all()
        best = int(f["at"])
        trace = f["trace"]
        assert (
            np.isfinite(trace).all()
            and len(trace) == 11
            and best == trace.argmin() * 100
        )
        sel = cr[:, np.isin(f["times"], [336, 351])]
        np.testing.assert_allclose(
            sel[val.repeat(2)].mean(), trace.min(), rtol=3e-6, atol=3e-6
        )
        used = f["used"]
        assert used.sum() == best * 32
        if arm == "uniform":
            assert not np.any(used[:335])
        elif arm == "native":
            assert not np.any(used[337:])
        else:
            assert used[ft.POSITION[arm]] == best * 32
        meta = {
            "src": src,
            "arm": arm,
            "repeat": r,
            "fold": i,
            "steps": best,
            "examples": int(used.sum()),
            "at_1630": used[336],
            "at_midnight": used[351],
            "n_train": train.sum() * 2,
            "n_validation": val.sum() * 2,
            "n_test": test.sum() * 2,
            "initial": trace[0],
            "validation": trace.min(),
        }
        return cr, future, train.repeat(2), test.repeat(2), meta


def pool(src, arm, r, n, nf, compare):
    fs = [check(src, arm, r, i, n, nf, compare) for i in range(5)]
    cr, future, train, test, meta = zip(*fs, strict=True)
    cr = np.stack(cr)
    train, test = np.stack(train), np.stack(test)
    assert (
        (train.sum(0) == 3).all()
        and (test.sum(0) == 1).all()
        and not (train & test).any()
    )
    return (
        (cr * train[..., None]).sum(0) / 3,
        (cr * test[..., None]).sum(0),
        np.mean(future, 0),
        meta,
    )


def weighted(g, days, x):
    # The same 3,999 weights for each method and time. Weight repeated forecasts
    # at a common date together. Include a column of ones for weighted means.
    g = np.unique(g, return_inverse=True)[1]
    b = (days - days.min()) // 14
    n, m = g.max() + 1, b.max() + 1
    v = np.zeros((n * m, x.shape[1] + 1))
    arr = np.c_[np.ones(len(g)), x]
    np.add.at(v, g * m + b, arr)
    rng = np.random.default_rng(744103)
    u = rng.exponential(size=(3999, n))
    w = rng.exponential(size=(3999, m))
    out = (u[:, :, None] * w[:, None, :]).reshape(3999, n * m) @ v
    np.testing.assert_allclose(out[:, :3], weights(g, days, arr[:, :3]), rtol=2e-10)
    return out[:, 1:] / out[:, 0:1]


def with_draws(g, days, data):
    # Rows: pooled estimate, results per repetition, then resampling draws.
    means = data.mean(axis=0)
    return np.vstack([means.mean(0), data.mean(1), weighted(g, days, means)])


def benefit(a, b):
    return 100 * (1 - b / a)


def contrast(y, t0, t1):
    return y[:, t0] - y[:, t1]


def bands(x, nrep):
    out = {}
    a = x[0]
    b = x[nrep + 1 :]
    out["mean"] = a
    out["min"] = x[1 : nrep + 1].min(axis=0)
    out["max"] = x[1 : nrep + 1].max(axis=0)
    out["lo"], out["hi"] = np.percentile(b, [2.5, 97.5], axis=0)
    sd = b.std(0)
    z = np.divide(b - a, sd, out=np.zeros_like(b), where=sd > 1.0e-10)
    critical = np.percentile(np.max(np.abs(z), axis=1), 95)
    out["sim_lo"], out["sim_hi"] = a - critical * sd, a + critical * sd
    return out


def stats(x, nrep):
    assert x.shape == (4000 + nrep,) and np.isfinite(x).all()
    lo, hi = np.percentile(x[nrep + 1 :], [2.5, 97.5])
    return dict(
        mean=x[0],
        lo=lo,
        hi=hi,
        minimum=x[1 : nrep + 1].min(),
        maximum=x[1 : nrep + 1].max(),
        **{f"run{r + 1}": x[r + 1] for r in range(nrep)},
    )


def summaries(src, nrep):
    _, _, _j, g, d = ft.ordered(src)
    g = g.repeat(2)
    d = d.ravel()
    _, jf, _, gf, df = ft.later(src)
    assert d.max() * 48 + 47 < df.min() * 48 - 351
    assert len(set(zip(jf, df, strict=True))) == len(jf)
    scores = {}
    choices = []
    compare = {}
    curves = []
    estimates = []
    for arm in ft.ARMS:
        gathered = [pool(src, arm, r, len(g), len(gf), compare) for r in range(nrep)]
        tr, te, later, info = zip(*gathered, strict=True)
        for part in info:
            choices.extend(part)
        assert np.array_equal(np.shape(tr), np.shape(te))
        a, b = np.split(with_draws(g, d, np.concatenate([tr, te], axis=2)), 2, axis=1)
        f = with_draws(gf, df, np.stack(later))
        t = ft.assessment(arm)
        i = int(np.flatnonzero(t == 336)[0])
        assert t[-1] == 351
        train = benefit(a[:, i, None], a)
        held = benefit(b[:, i, None], b)
        later = benefit(f[:, i, None], f)
        gain = b - a
        gap = held - train
        np.testing.assert_allclose(
            gap,
            100 * ((b / b[:, i, None]) * gain[:, i, None] - gain) / a[:, i, None],
            atol=1.0e-10,
        )
        values = {
            "train_loss": a,
            "held_loss": b,
            "later_loss": f,
            "gain": gain,
            "train_value": train,
            "held_value": held,
            "later_value": later,
            "gap": gap,
        }
        start = ft.POSITION.get(arm, 336)
        index = int(np.flatnonzero(t == start)[0])
        values["loss_of_gain"] = gain[:, index, None] - gain
        for metric, x in values.items():
            assert np.isfinite(x).all()
            c = bands(x, nrep)
            for k, pos in enumerate(t):
                curves.append(
                    dict(
                        src=src,
                        arm=arm,
                        metric=metric,
                        extra=int(pos - 336),
                        **{name: z[k] for name, z in c.items()},
                    )
                )
        scores[arm] = SimpleNamespace(
            t=t,
            i=i,
            train=a,
            held=b,
            later=f,
            gain=gain,
            gap=gap,
            vr=train[:, -1],
            vw=held[:, -1],
            vf=later[:, -1],
            future_early=f[:, i],
            future_mid=f[:, -1],
        )
    inc = scores["incumbent"]

    def emit(arm, metric, v):
        estimates.append(dict(src=src, arm=arm, metric=metric, **stats(v, nrep)))

    for arm, y in scores.items():
        for name, value in [
            ("train", y.vr),
            ("held", y.vw),
            ("later", y.vf),
            ("gap", y.gap[:, -1]),
            ("early_loss", y.future_early),
            ("midnight_loss", y.future_mid),
            ("early_cost", -benefit(inc.future_early, y.future_early)),
            ("new_policy", benefit(inc.future_early, y.future_mid)),
            ("extra_retraining", benefit(inc.future_mid, y.future_mid)),
            ("retraining_pp", 100 * (inc.future_mid - y.future_mid) / inc.future_early),
            ("gap_reduction", inc.gap[:, -1] - y.gap[:, -1]),
            ("absolute_gap_reduction", abs(inc.gap[:, -1]) - abs(y.gap[:, -1])),
            (
                "midnight_vs_uniform",
                benefit(scores["uniform"].future_mid, y.future_mid),
            ),
            (
                "early_vs_sampled",
                benefit(scores["native"].future_early, y.future_early),
            ),
            ("midnight_vs_sampled", benefit(scores["native"].future_mid, y.future_mid)),
        ]:
            emit(arm, name, value)
        if arm not in ft.CURVES:
            continue
        origin = ft.POSITION[arm] - 335
        direction = -1 if origin == 16 else 1
        for k in (0, 1, 7, 14, 15, 16):
            shifted = origin + k * direction
            if shifted < 0 or shifted > 16:
                continue
            emit(arm, f"gain_{k}", y.gain[:, shifted])
            emit(arm, f"drop_{k}", contrast(y.gain, origin, shifted))
        if origin in (0, 16):
            end = 16 - origin
            emit(arm, "rebound", contrast(y.gain, end, end - direction))
            emit(
                arm,
                "change_in_slope",
                contrast(y.gain, end, end - direction)
                - contrast(y.gain, end - direction, end - 2 * direction),
            )
        if arm in ft.ALIGNED:
            std = scores[arm.removeprefix("aligned_")]
            diff = std.gain - y.gain
            emit(arm, "difference_in_attenuation", contrast(diff, origin, -1))
            emit(arm, "change_at_assigned", -diff[:, origin])
            emit(arm, "change_at_midnight", -diff[:, -1])
            emit(
                arm, "assigned_cost", -benefit(std.later[:, origin], y.later[:, origin])
            )
            emit(arm, "aligned_midnight_value", benefit(std.future_mid, y.future_mid))
            drop = diff[:, origin, None] - diff
            c = bands(drop, nrep)
            for k, pos in enumerate(y.t):
                curves.append(
                    dict(
                        src=src,
                        arm=arm,
                        metric="difference_in_attenuation",
                        extra=int(pos - 336),
                        **{name: z[k] for name, z in c.items()},
                    )
                )
    return {"metrics": estimates, "curves": curves, "choices": choices}


def run(reps=ft.REPEATS, sources=ft.SOURCES, dest=None):
    if dest is None:
        dest = ft.OUT / ("tables" if reps == ft.REPEATS else f"interim{reps}")
    dest.mkdir(exist_ok=True, parents=True)
    data = [summaries(s, reps) for s in sources]
    for key in ("metrics", "curves", "choices"):
        df = pd.DataFrame(row for bundle in data for row in bundle[key])
        assert not df.isna().any().any()
        if key == "choices":
            assert len(df) == len(sources) * len(ft.ARMS) * 5 * reps
            assert not df.duplicated(["src", "arm", "repeat", "fold"]).any()
        else:
            assert not df.duplicated(
                ["src", "arm", "metric"] + (["extra"] if key == "curves" else [])
            ).any()
        tmp = dest / f"transfer_{key}.tmp"
        df.to_csv(tmp, index=False, float_format="%.11g")
        tmp.replace(dest / f"transfer_{key}.csv")
        print(key, len(df))
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repetitions", type=int, choices=range(1, ft.REPEATS + 1), default=ft.REPEATS
    )
    ap.add_argument(
        "--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES)
    )
    ap.add_argument("--dest", type=Path)
    args = ap.parse_args()
    run(args.repetitions, args.sources, args.dest)
