"""Estimate event distributions on the same holiday cases with no pretrained inputs.

Call with the repository .venv and CUDA_VISIBLE_DEVICES=0. CPU only.
"""

import argparse
import hashlib

import numpy as np
import pandas as pd
from event_transfer import DEST, panel

SOURCES = ("sense", "uci", "seattle")


def dataset(src, raw=False, weekdays_only=False):
    if raw and src == "sense":
        import holidays
        import raw_sense

        dates, y, meta = raw_sense.load()
        y = y.astype(float)
        group = pd.factorize(meta.trust)[0]
        holidays_uk = holidays.UK(subdiv="ENG", years=range(2022, 2027))
        h = np.array([t.date() in holidays_uk and t.weekday() < 5 for t in dates])
        local = pd.date_range(dates[0], periods=len(dates) + 1, tz="Europe/London", freq="D")
        y[(local[1:] - local[:-1]) != pd.Timedelta(days=1)] = np.nan
    else:
        dates, y, group, h = panel(src)
    w = dates.day_of_week.to_numpy()
    rows = []
    for i in np.flatnonzero(h & (w < 5)):
        if i < 7 or h[i - 7 : i].any():
            continue
        x = y[i - 7 : i].transpose(1, 0, 2)
        obs = np.isfinite(x)
        scale = np.nansum(x, axis=(1, 2)) / obs.sum((1, 2)).clip(1)
        use = (
            (obs.mean((1, 2)) >= 0.90)
            & (obs.mean(2).min(1) >= 0.65)
            & (scale > 0)
            & np.isfinite(y[i]).all(1)
        )
        j = np.flatnonzero(use)
        if not len(j):
            continue
        # For the proxy removal experiment keep eligibility identical. Recompute
        # every input including the scale and gap fills using weekdays alone.
        order = np.argsort(w[i - 7 : i])
        denom = scale.copy()
        if weekdays_only:
            x = x[:, order[:5]]
            obs = np.isfinite(x)
            scale = np.nansum(x, axis=(1, 2)) / obs.sum((1, 2)).clip(1)
            assert np.all(scale[j] > 0)
        t = x[j] / scale[j, None, None]
        count = obs[j].sum(1)
        fill = np.nansum(t, 1) / count.clip(1)
        t = np.where(obs[j], t, np.where(count > 0, fill, 1)[:, None])
        if not weekdays_only:
            t = t[:, order]
        rows.append(
            dict(
                x=t,
                score_multiplier=scale[j] / denom[j],
                dow=np.full(len(j), w[i]),
                y=y[i, j] / scale[j, None],
                j=j,
                g=group[j],
                i=np.full(len(j), i),
            )
        )
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    d["test"] = d["i"] >= (90 if src == "seattle" else 365)
    x = d["x"]
    work = x[:, :5].mean(1)
    if weekdays_only:
        d["work"] = work
        d["rough"] = np.median(np.abs(x - work[:, None]), (1, 2))
        d["profile"] = x.reshape(len(x), 5, 12, 4).mean(-1).reshape(len(x), -1)
        return d
    off = x[:, 5:].mean(1)
    d.update(work=work, off=off, base=x.mean(1), sun=x[:, 6], sat=x[:, 5])
    d["profile"] = (
        np.stack([work, x[:, 5], x[:, 6]], 1).reshape(len(x), 3, 12, 4).mean(-1).reshape(len(x), -1)
    )
    d["contrast"] = (work - off).mean(1)
    d["rough"] = np.median(np.abs(x[:, :5] - work[:, None]), (1, 2))
    d["sigma"] = np.sqrt(0.25 * (x.var(1).mean(1, keepdims=True)) + 0.75 * x.var(1)).clip(0.02)
    return d


def score(a, y):
    # rows are possible outcomes for a 48-step day.
    a = np.sort(np.maximum(a, 0), axis=0)
    n = len(a)
    k = (2 * np.arange(n) + 1) / n - 1
    return 100 * (np.abs(a - y).mean() - k @ a.mean(1) / n)


def summary(d, ids, L):
    names = list(L)
    losses = np.stack(list(L.values()), -1)
    j = d["j"][ids]
    g = d["g"][ids]
    t = d["i"][ids]
    _, sj, n = np.unique(j, return_inverse=True, return_counts=True)
    _, tg = np.unique(g, return_inverse=True)
    _, it = np.unique(t, return_inverse=True)
    W = 1 / n[sj]
    rng = np.random.default_rng(591)

    def weighted(b):
        b = W * b
        return (b @ losses) / b.sum(-1, keepdims=True)

    avg = weighted(np.ones((1, len(t))))[0]
    N = 2000
    draws = weighted(
        rng.exponential(size=(N, max(tg) + 1))[:, tg]
        * rng.exponential(size=(N, max(it) + 1))[:, it]
    )
    result = []
    for ref in names:
        col = names.index(ref)
        gain = 100 * (1 - avg / avg[col])
        delta = 100 * (1 - draws / draws[:, col, None])
        lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
        diff = (losses - losses[:, col, None]) * W[:, None]
        sw = (np.eye(max(sj) + 1)[sj].T @ diff < -1e-10).sum(0)
        gw = (np.eye(max(tg) + 1)[tg].T @ diff < -1e-10).sum(0)
        dw = (np.eye(max(it) + 1)[it].T @ diff < -1e-10).sum(0)
        for k, m in enumerate(names):
            result.append(
                dict(
                    cases=len(ids),
                    units=len(n),
                    clusters=max(tg) + 1,
                    dates=max(it) + 1,
                    model=m,
                    crps=avg[k],
                    reference=ref,
                    gain=gain[k],
                    lo=lo[k],
                    hi=hi[k],
                    unit_wins=sw[k],
                    group_wins=gw[k],
                    date_wins=dw[k],
                )
            )
    return pd.DataFrame(result)


def comparisons(d):
    from scipy.spatial.distance import cdist

    # Each site has only an ordinary week for estimating local features.
    ids = np.flatnonzero(d["test"])
    loss = []
    for day in np.unique(d["i"][ids]):
        selected = np.flatnonzero(d["i"] == day)
        hist = np.flatnonzero(d["i"] < day)
        features = cdist(d["profile"][selected], d["profile"][hist])
        # Every training response is from a completed earlier date.
        for r, k in enumerate(selected):
            train = hist[d["g"][hist] != d["g"][k]]
            assert len(np.unique(d["j"][train])) >= 16
            dist = features[r, d["g"][hist] != d["g"][k]]
            top = train[dist.argsort()[:32]]
            med = np.median(d["contrast"][train])
            same = train[(d["contrast"][train] > med) == (d["contrast"][k] > med)]
            assert set(d["g"][train]).isdisjoint({d["g"][k]})
            preds = {}
            for name, a in [("pool", train), ("type", same), ("nearest", top)]:
                preds[name] = d["y"][a]
                for b in ["base", "off", "sun"]:
                    preds[name + "_" + b] = d[b][k] + (d["y"][a] - d[b][a])
                preds[name + "_scaled"] = (
                    d["off"][k] + (d["y"][a] - d["off"][a]) * d["sigma"][k] / d["sigma"][a]
                )
                # Relative to a simple blend of the two weekend days.
                blend = 0.75 * d["sun"] + 0.25 * d["sat"]
                preds[name + "_blend"] = (
                    blend[k] + (d["y"][a] - blend[a]) * d["sigma"][k] / d["sigma"][a]
                )
            preds["local_off"] = d["x"][k, 5:]
            preds["local_all"] = d["x"][k]
            loss.append({name: score(v, d["y"][k]) for name, v in preds.items()})
    return ids, pd.DataFrame(loss).to_dict("list")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=SOURCES, nargs="+", default=SOURCES)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for src in args.source:
        d = dataset(src, args.raw)
        ids, L = comparisons(d)
        table = summary(d, ids, L)
        assert len(ids) == dict(sense=815, uci=640, seattle=2261)[src]
        key = hashlib.sha256(
            np.stack([d[k][ids] for k in ["i", "j", "g"]], 1).astype("<i8").tobytes()
        ).hexdigest()
        print(src, key, len(d["i"]), len(ids), flush=True)
        print(
            table.query("reference=='pool_off'")
            .sort_values("crps")
            .round(3)
            .to_string(index=False),
            flush=True,
        )
        path = DEST / (src + "_profiles.csv")
        if args.raw and path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), table, rtol=1e-10)
            print("Raw reproduction matched", flush=True)
        else:
            table.to_csv(path, index=False)


if __name__ == "__main__":
    main()
