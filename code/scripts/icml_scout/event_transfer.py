"""Exploratory event transfer with 7 days of target history, at midnight.

CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 ~/fm-envs/chronos3/bin/python -B code/scripts/icml_scout/event_transfer.py
Use --checks to run the calendar and donor controls on the identical holiday cases.
Use --align for the separate analysis of weekday alignment.
Use --traffic to replicate the alignment comparison in Seattle.
Use --mix for historical and hindsight forecast combinations on all three panels.
No site-level data or predictions are written. Public dates from holidays 0.104.
"""

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if os.getenv("CUDA_VISIBLE_DEVICES") != "0":
    raise ValueError("This experiment is restricted to physical GPU 0.")
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/icml_2027"))
import uci  # noqa: E402

PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DEST = ROOT / "results/experiments/icml_scout/transfer"
HUB = Path.home() / ".cache/huggingface/hub"
BASE = HUB / "models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"
PT = [
    "2012-01-01",
    "2012-04-06",
    "2012-04-08",
    "2012-04-25",
    "2012-05-01",
    "2012-06-07",
    "2012-06-10",
    "2012-08-15",
    "2012-10-05",
    "2012-11-01",
    "2012-12-01",
    "2012-12-08",
    "2012-12-25",
    "2013-01-01",
    "2013-03-29",
    "2013-03-31",
    "2013-04-25",
    "2013-05-01",
    "2013-06-10",
    "2013-08-15",
    "2013-12-08",
    "2013-12-25",
    "2014-01-01",
    "2014-04-18",
    "2014-04-20",
    "2014-04-25",
    "2014-05-01",
    "2014-06-10",
    "2014-08-15",
    "2014-12-08",
    "2014-12-25",
]
K = 4


def panel(source):
    if source == "seattle":
        import pyarrow.parquet as pq

        path = (
            HUB
            / "datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc/LOOP_SEATTLE/5T/train-00000-of-00001.parquet"
        )
        with path.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == "fcf531408c45ba5cdc335b034ea92d96ea0249fb3e58c89ffc22604dfc47609a"
            )
        dates = pd.date_range("2015-01-01", "2015-12-31")
        ts = pd.date_range(dates[0], periods=365 * 288, freq="5min")
        rows = []
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=8, columns=["target", "timestamp"]
        ):
            for item, stamps in zip(batch["target"], batch["timestamp"], strict=True):
                assert np.array_equal(stamps.values.to_numpy(), ts.to_numpy())  # noqa: PD011
                rows.append(item.values.to_numpy().reshape(365, 48, 6).mean(-1))  # noqa: PD011
        assert len(rows) == 323
        y = np.stack(rows, axis=1).astype(float)
        y[dates.isin(pd.to_datetime(["2015-03-08", "2015-11-01"]))] = np.nan
        group = np.arange(y.shape[1])
        us = [
            "01-01",
            "01-19",
            "02-16",
            "05-25",
            "07-03",
            "07-04",
            "09-07",
            "10-12",
            "11-11",
            "11-26",
            "12-25",
        ]
        h = dates.isin(pd.to_datetime(["2015-" + d for d in us]))
    elif source == "sense":
        p = np.load(PANEL / "panel.npz")
        dates = pd.DatetimeIndex(pd.to_datetime(p["day"][::48]))
        y = p["y"].reshape(len(dates), 48, -1).transpose(0, 2, 1).astype(float)
        y[p["clock_change"][::48].astype(bool)] = np.nan
        group = pd.factorize(pd.read_csv(PANEL / "roster.csv").sort_values("j").trust)[0]
        h = p["holiday"][::48].astype(bool)
    else:
        dates, y, group, _, _ = uci.load(final=True)
        y = y[:, :64].copy()
        group = group[:64]
        h = dates.isin(pd.to_datetime(PT))
    return dates, y, group, h


def cases(source):
    dates, y, group, h = panel(source)
    w = dates.day_of_week.to_numpy()
    idx = np.arange(len(y))
    prior_hol = np.r_[False, np.convolve(h.astype(int), np.ones(7), "full")[: len(y) - 1] > 0]
    event = (idx >= 7) & h & (w < 5) & ~prior_hol
    ordinary = (idx >= 7) & ~h & (w < 5) & ~prior_hol
    events = np.flatnonzero(event)
    # Ordinary comparison on the same weekday, 14 days earlier when eligible.
    schedule = sorted(
        set(
            [i for i in events if i >= 365]
            + [i - 14 for i in events if i >= 379 and ordinary[i - 14]]
        )
    )
    if source == "seattle":
        schedule = [i for i in events if i >= 90]
    rng = np.random.default_rng(18031)
    bank = {}

    def pack(i):
        if i not in bank:
            assert i >= 7
            t = y[i - 7 : i].transpose(1, 0, 2)
            parts = t.reshape(len(group), -1)
            scale = np.nan_to_num(parts, nan=0).sum(1) / np.isfinite(parts).sum(1).clip(1)
            ok = (
                (np.isfinite(parts).mean(1) >= 0.90)
                & (np.isfinite(t).mean(2).min(1) >= 0.65)
                & (scale > 0)
            )
            p = t / np.where(ok, scale, 1)[:, None, None]
            # Fill gaps within the available week only, first by time of day.
            count = np.isfinite(p).sum(1)
            fill = np.nansum(p, 1) / count.clip(1)
            p = np.where(np.isfinite(p), p, np.where(count > 0, fill, 1)[:, None])
            dow = w[i - 7 : i]
            shapes = np.stack(
                [p[:, dow < 5].mean(1), p[:, dow == 5][:, 0], p[:, dow == 6][:, 0]], axis=1
            )
            f = shapes.reshape(len(group), 3, 12, 4).mean(-1).reshape(len(group), -1)
            bank[i] = (ok, scale, p, shapes, f)
        return bank[i]

    rows = []
    for i in schedule:
        assert not h[i - 7 : i].any()
        ok, s, p, shapes, f = pack(i)
        hist = np.flatnonzero((event if event[i] else ordinary) & (idx < i))
        if not event[i]:
            hist = hist[w[hist] == w[i]][-30:]
        assert (hist + 1 <= i).all()
        valid = np.array([pack(k)[0] & np.isfinite(y[k]).all(1) for k in hist])
        a, b = np.where(valid)
        ka = hist[a]
        feat = np.array([pack(k)[4][customer] for k, customer in zip(ka, b, strict=True)])
        resp = np.array(
            [y[k, customer] / pack(k)[1][customer] for k, customer in zip(ka, b, strict=True)]
        )
        for j in np.flatnonzero(ok & np.isfinite(y[i]).all(1)):
            # Exclude all sites of the target trust, or the target customer.
            keep = np.flatnonzero(group[b] != group[j])
            if len(np.unique(b[keep])) < 16:
                continue
            assert np.all(ka[keep] < i) and not np.isin(group[j], group[b[keep]])
            dist = ((feat[keep] - f[j]) ** 2).mean(1)

            def distinct(order, n, keep=keep, b=b):
                perm = keep[order]
                return perm[np.sort(np.unique(b[perm], return_index=True)[1])[:n]]

            match = distinct(np.argsort(dist), 16)
            random = distinct(rng.permutation(len(keep)), K)

            def demonstrations(t, ka=ka, b=b, resp=resp):
                return np.stack([np.vstack([pack(ka[z])[2][b[z]], resp[z]]) for z in t])

            # Pooled ridge trained only on completed examples from outside this group.
            X = feat[keep]
            center = X.mean(0)
            X = X - center
            out = resp[keep]
            shift = (f[j] - center) @ np.linalg.solve(
                X.T @ X + 0.01 * len(keep) * np.eye(X.shape[1]), X.T @ out
            )
            fit = shift + out.mean(0)
            err = (
                out
                - out.mean(0)
                - X @ np.linalg.solve(X.T @ X + 0.01 * len(keep) * np.eye(X.shape[1]), X.T @ out)
            )
            # All past examples, same empirical residual quantiles for the ridge baseline.
            empirical = np.maximum(
                0, fit[None] + np.quantile(err, (np.arange(64) + 0.5) / 64, axis=0)
            )
            # Comparison with time-aligned donors, no readings of the forecast day.
            current = np.flatnonzero(ok & (group != group[j]))
            if len(current) < K:
                continue
            near = current[np.argsort(((f[current] - f[j]) ** 2).mean(1))[:K]]
            rnd = rng.choice(current, K, replace=False)
            history = 90 if source == "seattle" else 365
            old = y[i - history : i, j].reshape(-1).copy() / s[j]
            rows.append(
                dict(
                    j=j,
                    g=group[j],
                    i=i,
                    event=event[i],
                    x=p[j],
                    target=y[i, j] / s[j],
                    random=demonstrations(random),
                    match=demonstrations(match[:K]),
                    peers=resp[match],
                    sun=shapes[j, 2],
                    ridge=empirical,
                    old=old,
                    flag=np.repeat(h[i - history : i], 48),
                    rnd=p[rnd],
                    near=p[near],
                    dow=w[i],
                    recent=dates[i]
                    >= pd.Timestamp("2025-06-01" if source == "sense" else "2014-01-01"),
                    match_dow=w[ka[match[:K]]],
                    match_groups=group[b[match[:K]]],
                    random_dow=w[ka[random]],
                )
            )
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def score(q, y, weights=None):
    if weights is None:
        weights = np.ones(q.shape[-1]) / q.shape[-1]
    factor = 2 * np.cumsum(weights) - weights - 1
    z = np.sort(q.astype(float), axis=-1)
    return 100 * ((abs(z - y[..., None]) - factor * z) * weights).sum(-1).mean(1)


def report(d, loss, checks=False):
    out = []
    samples = [("holiday", d["event"]), ("ordinary", ~d["event"])]
    if checks:
        samples.append(("late_holiday", d["event"] & d["recent"]))
    for tag, use in samples:
        if not use.any():
            continue
        dates, ix = np.unique(d["i"][use], return_inverse=True)
        groups, gx = np.unique(d["g"][use], return_inverse=True)
        _, sx, counts = np.unique(d["j"][use], return_inverse=True, return_counts=True)
        rng = np.random.default_rng(700)
        b = rng.exponential(size=(2000, len(dates)))[:, ix]
        b *= rng.exponential(size=(2000, len(groups)))[:, gx]
        weights = np.vstack([np.ones(len(sx)), b]) / counts[sx]
        weights = weights / weights.sum(1, keepdims=True)
        scores = weights @ np.stack(list(loss.values()), 1)[use]
        names = list(loss)
        for ref in (
            names
            if checks or "match_calendar" in names
            else ["week_flag", "random_event", "matched_event", "ridge", "year_flag"]
        ):
            for col, name in enumerate(names):
                delta = 100 * (1 - scores[:, col] / scores[:, names.index(ref)])
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                out.append(
                    dict(
                        sample=tag,
                        cases=int(use.sum()),
                        sites=len(counts),
                        clusters=len(groups),
                        dates=len(dates),
                        model=name,
                        crps=scores[0, col],
                        reference=ref,
                        gain=delta[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    return pd.DataFrame(out)


def mixture_gap(local, peer, wt):
    """Integral of squared CDF difference, in the same units as score()."""
    out = []
    for i in range(0, len(local), 96):
        x = np.concatenate([local[i : i + 96], peer[i : i + 96]], -1)
        order = np.argsort(x, axis=-1)
        dx = np.diff(np.take_along_axis(x, order, axis=-1).astype(float), axis=-1)
        delta = np.cumsum(np.r_[wt, -wt][order], axis=-1)[..., :-1]
        out.append(100 * (dx * delta**2).sum(-1).mean(1))
    return np.concatenate(out)


def combine(d, local, peer, wt, source):
    a = score(local, d["target"], wt)
    b = score(peer, d["target"], wt)
    gap = mixture_gap(local, peer, wt)

    # Minimise CRPS of a linear pool, with equal series weight in the fit.
    def fit(ix):
        if not ix.any():
            return 0.5
        _, site, cnt = np.unique(d["j"][ix], return_inverse=True, return_counts=True)
        s = 1 / cnt[site]
        if s @ gap[ix] < 1e-10:
            return 0.5
        return float(np.clip(0.5 + 0.5 * (s @ (a[ix] - b[ix])) / (s @ gap[ix]), 0, 1))

    def eval_loss(w):
        return (1 - w) * a + w * b - w * (1 - w) * gap

    w = fit(np.ones(len(a), bool))
    rolling = np.zeros_like(a)
    for day, group in np.unique(np.stack([d["i"], d["g"]], 1), axis=0):
        use = (d["i"] < day) & (d["g"] != group) & (d["match_groups"] != group).all(1)
        rolling[(d["i"] == day) & (d["g"] == group)] = fit(use)
    assert np.all(d["match_groups"] != d["g"][:, None])
    loss = {
        "weekend": a,
        "match_calendar": b,
        "equal": eval_loss(0.5),
        "earlier": eval_loss(rolling),
        "hindsight_fixed": eval_loss(w),
    }
    table = report(d, loss)
    table["hindsight_weight"] = w
    table["earlier_mean_weight"] = rolling.mean()
    assert (
        table.loc[table.model.eq("hindsight_fixed"), "crps"].iloc[0]
        <= table.crps[table.model.isin(["weekend", "match_calendar", "equal"])].min() + 1e-7
    )
    table.to_csv(DEST / (source + "_mix.csv"), index=False)
    print(table[table.reference.eq("weekend")].round(3).to_string(index=False), flush=True)


@torch.inference_mode()
def run():
    from chronos import Chronos3Pipeline

    DEST.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(18031)
    torch.set_num_threads(1)
    pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
    model = pipe.model.eval()
    levels = np.asarray(pipe.quantiles)
    wt = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    t0 = time.monotonic()
    mix = "--mix" in sys.argv
    sources = ["seattle"] if "--traffic" in sys.argv else ["sense", "uci"]
    if mix:
        sources = ["sense", "uci", "seattle"]
    for source in sources:
        d = cases(source)
        align = "--align" in sys.argv or source == "seattle"
        checks = "--checks" in sys.argv or align or mix
        if checks:
            d = {key: z[d["event"]] for key, z in d.items()}
        y = d["target"]
        n = len(y)
        print(source, n, "cases", round(time.monotonic() - t0, 1), flush=True)
        loss = {}

        def predict(ctx, fc):
            assert (
                ctx.ndim == 3
                and fc.shape == (len(ctx), ctx.shape[1], 48)
                and np.isnan(fc[:, 0]).all()
            )
            m, t = ctx.shape[1:]
            batch = 8 if t > 1000 else 48
            buf = []
            for start in range(0, len(ctx), batch):
                x = torch.as_tensor(ctx[start : start + batch], device="cuda", dtype=torch.float32)
                fut = torch.as_tensor(fc[start : start + batch], device="cuda", dtype=torch.float32)
                ids = torch.arange(len(x), device="cuda").repeat_interleave(m)
                z = model(
                    context=x.flatten(0, 1),
                    group_ids=ids,
                    num_output_patches=3,
                    future_covariates=fut.flatten(0, 1),
                ).quantile_preds
                buf.append(z[::m].transpose(1, 2).float().cpu().numpy())
            q = np.concatenate(buf)
            assert q.shape == (len(ctx), 48, len(levels)) and np.isfinite(q).all()
            return np.maximum(q, 0)

        x = d["x"].reshape(n, 1, -1)
        flag = np.zeros_like(x)
        ev = np.broadcast_to(d["event"][:, None, None], (n, 1, 48))
        miss = np.full((n, 1, 48), np.nan)

        def pred(name, c, f, loss=loss, y=y):
            q = predict(c, f)
            loss[name] = score(q, y, wt)
            print(name, round(time.monotonic() - t0, 1), flush=True)
            return q

        if mix:
            day = (d["dow"][:, None] + np.arange(7)) % 7
            weekend = np.repeat(day >= 5, 48, axis=1)[:, None]
            local = predict(np.concatenate([x, weekend], 1), np.concatenate([miss, ev], 1))
            z = d["match"]
            order = (day[:, None, :] - d["match_dow"][:, :, None]) % 7
            aligned = np.take_along_axis(z[:, :, :7], order[..., None], axis=2)
            peer = predict(
                np.concatenate([x, aligned.reshape(n, K, -1)], 1),
                np.concatenate([miss, z[:, :, 7]], 1),
            )
            combine(d, local, peer, wt, source)
            continue
        pred("week", x, miss)
        q = pred("week_flag", np.concatenate([x, flag], axis=1), np.concatenate([miss, ev], axis=1))
        day = (d["dow"][:, None] + np.arange(7)) % 7
        sunday = np.repeat(day == 6, 48, axis=1)[:, None]
        pred("sunday_flag", np.concatenate([x, sunday], 1), np.concatenate([miss, ev], 1))
        if checks:
            # Weekend and holiday represented by the same label. The previous
            # week contains both label values, independently of past events.
            weekend = np.repeat(day >= 5, 48, axis=1)[:, None]
            pred("weekend", np.concatenate([x, weekend], 1), np.concatenate([miss, ev], 1))
            if align:
                for key in ["random", "match"]:
                    z = d[key]
                    known = np.concatenate([miss, z[:, :, 7]], 1)
                    base = z[:, :, :7]
                    pred(key + "_raw", np.concatenate([x, base.reshape(n, K, -1)], 1), known)
                    order = (day[:, None, :] - d[key + "_dow"][:, :, None]) % 7
                    # Match day of week, keeping the complete holiday intact.
                    aligned = np.take_along_axis(base, order[..., None], axis=2)
                    context = np.concatenate([x, aligned.reshape(n, K, -1)], 1)
                    pred(key + "_calendar", context, known)
                    pred(key + "_hidden", context, np.repeat(miss, K + 1, axis=1))
                    # Align cyclically without weekday labels. Only the previous week enters.
                    cost = np.stack(
                        [
                            ((np.roll(base, k, axis=2) - d["x"][:, None]) ** 2).mean((2, 3))
                            for k in range(7)
                        ],
                        axis=-1,
                    )
                    shift = cost.argmin(-1)
                    positions = (np.arange(7)[None, None, :] - shift[..., None]) % 7
                    rolled = np.take_along_axis(base, positions[..., None], axis=2)
                    pred(key + "_cyclic", np.concatenate([x, rolled.reshape(n, K, -1)], 1), known)
                    if key == "match":
                        pred(
                            "shift_one_day",
                            np.concatenate([x, np.roll(aligned, 1, axis=2).reshape(n, K, -1)], 1),
                            known,
                        )
                        pred(
                            "past_sunday",
                            context,
                            np.concatenate(
                                [
                                    miss,
                                    aligned[
                                        np.arange(n)[:, None],
                                        np.arange(K)[None, :],
                                        (6 - d["dow"][:, None]) % 7,
                                    ],
                                ],
                                1,
                            ),
                        )
                        pred(
                            "aligned_weekend",
                            np.concatenate([context, weekend], 1),
                            np.concatenate([known, ev], 1),
                        )
                loss["ridge"] = score(d["ridge"].transpose(0, 2, 1), y)
                if source == "seattle":
                    week_days = (d["dow"][:, None] + np.arange(-90, 0)) % 7
                    label = np.where(
                        d["flag"].any(1)[:, None], d["flag"], np.repeat(week_days >= 5, 48, axis=1)
                    )
                    pred(
                        "local_90",
                        np.stack([d["old"], label], 1),
                        np.concatenate([miss, ev], 1),
                    )
                table = report(d, loss, checks=source != "seattle")
                table.to_csv(DEST / (source + "_align.csv"), index=False)
                print(
                    table[table.reference.eq("weekend")].round(2).to_string(index=False), flush=True
                )
                continue
            for mode in ["rnd", "near"]:
                pred(
                    "now_unflagged_" + mode,
                    np.concatenate([x, d[mode].reshape(n, K, -1)], 1),
                    np.repeat(miss, K + 1, axis=1),
                )
            for mode in ["random", "match", "aligned"]:
                z = d["match" if mode == "aligned" else mode].copy()
                if mode == "aligned":
                    # Rotate only already completed donor days to align weekdays.
                    order = (day[:, None, :] - d["match_dow"][:, :, None]) % 7
                    z[:, :, :7] = np.take_along_axis(z[:, :, :7], order[..., None], axis=2)
                context = np.concatenate([x, z[:, :, :7].reshape(n, K, -1)], 1)
                future = np.concatenate([miss, z[:, :, 7]], 1)
                pred(mode + "_unflagged", context, future)
                if mode == "match":
                    pred("masked_unflagged", context, np.repeat(miss, K + 1, axis=1))
                    pred(
                        "matched_event",
                        np.concatenate([x, flag, z[:, :, :7].reshape(n, K, -1)], 1),
                        np.concatenate([miss, ev, z[:, :, 7]], 1),
                    )
                    pred(
                        "match_weekend",
                        np.concatenate([context, weekend], 1),
                        np.concatenate([future, ev], 1),
                    )
            loss["ridge"] = score(d["ridge"].transpose(0, 2, 1), y)
            for days in [14, 30, 90]:
                local = d["old"][:, -days * 48 :]
                past = d["flag"][:, -days * 48 :]
                dow = (d["dow"][:, None] + np.arange(-days, 0)) % 7
                # Use the simple weekend label when no earlier holiday is available.
                label = np.where(past.any(1)[:, None], past, np.repeat(dow >= 5, 48, axis=1))
                pred(f"local_{days}", np.stack([local, label], 1), np.concatenate([miss, ev], 1))
            table = report(d, loss, checks=True)
            table.to_csv(DEST / (source + "_checks.csv"), index=False)
            print(table[table.reference.eq("week")].round(2).to_string(index=False), flush=True)
            continue
        for mode in ["rnd", "near"]:
            pred(
                "current_" + mode,
                np.concatenate([x, flag, d[mode].reshape(n, K, -1)], 1),
                np.concatenate([miss, ev, np.repeat(miss, K, axis=1)], 1),
            )
        for mode, lbl in [("random", "random_event"), ("match", "matched_event")]:
            z = d[mode]
            pred(
                lbl,
                np.concatenate([x, flag, z[:, :, :7].reshape(n, K, -1)], 1),
                np.concatenate([miss, ev, z[:, :, 7]], 1),
            )
            if mode == "match":
                pred(
                    "masked_event",
                    np.concatenate([x, flag, z[:, :, :7].reshape(n, K, -1)], 1),
                    np.concatenate([miss, ev, np.repeat(miss, K, axis=1)], 1),
                )
        # Sunday proxy uses the local Sunday profile with spread from the weekday forecast.
        proxy = np.maximum(
            0, q - q[:, :, np.argmin(abs(levels - 0.5)), None] + d["sun"][:, :, None]
        )
        loss["sunday_proxy"] = score(np.where(ev.transpose(0, 2, 1), proxy, q), y, wt)
        loss["peers_4"] = score(d["peers"][:, :K].transpose(0, 2, 1), y)
        loss["peers_16"] = score(d["peers"].transpose(0, 2, 1), y)
        loss["ridge"] = score(d["ridge"].transpose(0, 2, 1), y)
        print({m: round(float(v[d["event"]].mean()), 2) for m, v in loss.items()}, flush=True)
        pred("year_flag", np.stack([d["old"], d["flag"]], 1), np.concatenate([miss, ev], 1))
        table = report(d, loss)
        table.to_csv(DEST / (source + ".csv"), index=False)
        print(table[table.reference.eq("week_flag")].round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
