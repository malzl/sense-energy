"""Conditional distribution recalibration from local, matured demand PIT histograms.

Each calibration model predicts a quantile function of the PIT. Compose it with
the complete native inverse CDF. No observed test value is a predictor until
its 24-hour lead block is fully observed. No site attributes or weather inputs
enter this second stage. The learned methods share labels, inputs and updates.
"""

import numpy as np
from numba import njit
from scipy.special import comb, ndtr, ndtri
from sklearn.ensemble import RandomForestRegressor
from verify import exact

NAMES = ("qrf_pit", "drn_pit", "bqn_pit")


def descriptors(h, p):
    """Estimate recent miscalibration patterns, shrinking sparse cells to identity."""
    n, s, c, _ = h.shape
    masses = np.diff(np.r_[0, p, 1])
    z = ndtri(np.cumsum(masses) - 0.5 * masses)
    x = [
        np.arange(s)[None, :, None] / (s - 1),
        np.cos(np.arange(c) * np.pi / 2),
        np.sin(np.arange(c) * np.pi / 2),
    ]
    for counts, prior in [
        (h, 12 * 14),
        (h.sum(2, keepdims=True), 48 * 14),
        (h.sum(1, keepdims=True), 12 * 14 * 7),
        (h.sum(0, keepdims=True), 12 * 14 * n),
    ]:
        smooth = counts + prior * masses
        prob = smooth / smooth.sum(-1, keepdims=True)
        x.extend([prob @ z, prob @ (z * z) - 1, prob @ (z < -1.28), prob @ (z > 1.28)])
    return np.stack(np.broadcast_arrays(*x), axis=-1).reshape(n * s * c, -1)


@njit(cache=True)
def accumulate(sums, leaves, counts):
    for i in range(len(leaves)):
        for k in range(counts.shape[1]):
            sums[leaves[i], k] += counts[i, k]


def forest(X, H, Q, p, seed):
    """QRF. Average the observation-weighted leaf histograms, then invert the CDF."""
    count = H.sum(1)
    masses = np.diff(np.r_[0, p, 1])
    z = ndtri(masses.cumsum() - 0.5 * masses)
    labels = np.column_stack([H @ z, H @ (z * z)]) / count[:, None]
    rf = RandomForestRegressor(
        n_estimators=16,
        max_features=0.6,
        max_depth=8,
        min_samples_leaf=48,
        bootstrap=False,
        n_jobs=1,
        random_state=seed,
    )
    rf.fit(X, labels, sample_weight=count)
    prob = np.zeros((len(Q), len(masses)))
    for tree in rf.estimators_:
        sums = np.zeros((tree.tree_.node_count, len(masses)))
        accumulate(sums, tree.apply(X), H)
        leaf = sums[tree.apply(Q)]
        prob += leaf / leaf.sum(1, keepdims=True)
    # A small uniform component makes the inverse continuous and keeps tail support.
    prob = 0.95 * prob / len(rf.estimators_) + 0.05 * masses
    return invert(prob, p)


@njit(cache=True)
def invert(prob, p):
    edges = np.empty(len(p) + 2)
    edges[0] = 0.0
    edges[1:-1] = p
    edges[-1] = 1.0
    out = np.empty((len(prob), len(p)))
    for j in range(len(prob)):
        out[j] = np.interp(p, np.concatenate((np.zeros(1), prob[j].cumsum())), edges)
    return out


def networks(X, H, Q, p, seed):
    """DRN on normal scores and ordered Bernstein quantiles of the PIT."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)

    def tensor(z):
        return torch.as_tensor(z, dtype=torch.float32, device="cpu")

    center = X.mean(0)
    scale = X.std(0).clip(min=0.02)
    train = tensor((X - center) / scale).clamp(-5, 5)
    future = tensor((Q - center) / scale).clamp(-5, 5)
    masses = np.diff(np.r_[0, p, 1])
    mid = masses.cumsum() - 0.5 * masses
    # Score the CDF of PIT bins by exact multinomial likelihood for the DRN.
    cuts = tensor(ndtri(p))
    count = tensor(H.sum(1))
    frequency = tensor(H)
    # Integrated quantile loss for the Bernstein net. Midpoints represent PIT bins.
    degree = 12
    ks = np.arange(degree + 1)[:, None]
    basis = tensor(comb(degree, ks) * p[None, :] ** ks * (1 - p[None, :]) ** (degree - ks))
    ps = tensor(p)
    weights = tensor(np.diff(np.r_[0, (p[1:] + p[:-1]) * 0.5, 1.0]))
    y = tensor(mid)
    cdf = nn.functional.pad(frequency.cumsum(1), (1, 0))
    moment = nn.functional.pad((frequency * y).cumsum(1), (1, 0))

    def net(outputs):
        model = nn.Sequential(nn.Linear(X.shape[1], 24), nn.Tanh(), nn.Linear(24, outputs))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        return model

    drn, bqn = net(2), net(degree)
    optimizer = torch.optim.Adam(
        [*drn.parameters(), *bqn.parameters()], lr=0.012, weight_decay=0.00002
    )

    def parameters(x):
        raw = drn(x)
        mean = raw[:, 0:1].tanh()
        sd = (0.65 * raw[:, 1:2].tanh()).exp()
        # Positive spacings imply ordered coefficients with endpoints 0 and 1.
        coef = nn.functional.pad(bqn(x).softmax(1).cumsum(1), (1, 0))
        return mean, sd, coef @ basis

    for _ in range(24):
        # Even coverage of the available training rows across updates. No test subsampling.
        ids = torch.randint(len(train), (min(len(train), 1024),))
        mu, sd, q = parameters(train[ids])
        F = torch.special.ndtr((cuts - mu) / sd)
        mass = nn.functional.pad(F, (0, 1), value=1.0) - nn.functional.pad(F, (1, 0))
        likelihood = -(frequency[ids] * mass.clamp_min(1e-8).log()).sum() / count[ids].sum()
        below = torch.searchsorted(y, q.detach())
        # E[rho_p(Y-q)] = p(E[Y]-q) + E[(q-Y)_+]
        cum = cdf[ids].gather(1, below)
        partial = moment[ids].gather(1, below)
        loss = ps * (moment[ids, -1:] - q * count[ids, None]) + q * cum - partial
        pinball = (loss * weights).sum() / count[ids].sum()
        optimizer.zero_grad()
        (likelihood + 10.0 * pinball).backward()
        optimizer.step()
    with torch.no_grad():
        mu, sd, q = parameters(future)
        return ndtr(mu.numpy() + sd.numpy() * ndtri(p)), q.numpy().clip(0, 1)


def learned_maps(updates, origins, p):
    """Freeze each mapping at the first issue of its 28-day block.

    Past rows pair the previous 56 days of reliability features with counts in
    the next 14 days. They enter fitting only once all seven lead days end.
    """
    n = updates.shape[1]
    ids = (origins - origins[0]) // (14 * 48)
    labels = np.zeros((ids.max() + 1, *updates.shape[1:]), np.int32)
    ends = []
    features = []
    maps = []
    support = []
    for g in range(len(labels)):
        use = np.flatnonzero(ids == g)
        start = origins[use[0]]
        ends.append(origins[use[-1]] + 336)
        h = np.zeros_like(labels[g])
        for d in range(7):
            end = origins + 48 * (d + 1)
            eligible = (end <= start) & (end > start - 56 * 48)
            assert (origins[eligible] < start).all()
            h[:, d] = updates[eligible, :, d].sum(0)
        features.append(descriptors(h, p))
        labels[g] = updates[use].sum(0)
        if g % 2:
            continue
        training = np.flatnonzero(np.asarray(ends) <= start)
        support.append(len(training))
        if not len(training):
            maps.append(np.broadcast_to(np.arange(len(p)), (3, n, 7, 4, len(p))).copy())
            continue
        assert np.max(np.array(ends)[training]) <= start
        X = np.concatenate([features[k] for k in training])
        H = labels[training].reshape(-1, len(p) + 1).astype(float)
        valid = H.sum(1) > 0
        H, X = H[valid], X[valid]
        seed = 20261222 + g
        query = features[g]
        a = forest(X, H, query, p, seed)
        b, c = networks(X, H, query, p, seed)
        prob = np.stack([a, b, c]).reshape(3, n, 7, 4, len(p))
        np.testing.assert_array_less(-1e-6, np.diff(prob, axis=-1))
        maps.append(np.interp(np.maximum.accumulate(prob, axis=-1), p, np.arange(len(p))))
    return ids // 2, np.stack(maps), np.array(support)


@njit(cache=True)
def score_conditional(q, p, obs, thr, slot, maps, ranks):
    z = np.empty(len(p))
    output = np.zeros((3, len(q), 7, 14))
    i05, i10, i25, i50, i75, i90, i95 = [
        np.searchsorted(p, v) for v in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    ]
    for i in range(len(q)):
        for h in range(336):
            y = obs[i, h]
            if not np.isfinite(y):
                continue
            d = h // 48
            c = ((slot + h) % 48) // 12
            x = q[i, h]
            event = int(y > thr[i])
            for j in range(3):
                ix = maps[j, i, d, c]
                for k in range(len(p)):
                    left = int(ix[k])
                    z[k] = x[left] + (ix[k] - left) * (x[min(left + 1, len(p) - 1)] - x[left])
                crps, tail, prob = exact(z, p, y, thr[i])
                row = output[j, i, d]
                row[0] += 1
                row[1] += crps
                row[2] += abs(z[i50] - y)
                row[3] += z[i50] - y
                row[4] += int(z[i25] <= y <= z[i75])
                row[5] += int(z[i10] <= y <= z[i90])
                row[6] += int(z[i05] <= y <= z[i95])
                row[7] += z[i90] - z[i10]
                row[8] += tail
                row[9] += (prob - event) ** 2
                row[10] += event
                row[11] += prob
                row[12] += int(y > z[i90])
                row[13] += int(y < z[i10])
                ranks[j, d, np.searchsorted(z, y)] += 1
    return output


def evaluate_learned(key, offset=0, smoke=False, issued=None):
    import time

    from recalibrate import FIELDS, ROOT, VISITS, Replay, forecast, load

    started = time.monotonic()
    label = key if issued is None else "emos_" + key
    path = ROOT / "learned" / f"{label}_{offset:02d}.npz"
    if path.exists() and not smoke:
        return
    a = load("visit" if key in VISITS else "main")
    with np.load(ROOT / path.name) as f:
        np.testing.assert_array_equal(f["split"], a["split"])
        np.testing.assert_array_equal(f["anchors"], a["anchors"])
        p = f["levels"]
        updates = f["updates"]
        base = f["blocks"][0]
    origins = a["anchors"] + offset
    ids = (origins - origins[0]) // (14 * 48)
    labels, curves, support = learned_maps(updates, origins, p)
    print(key, "fitted", support, round(time.monotonic() - started, 1), flush=True)
    replay = Replay(key[4:]) if key.startswith("cpu_") and issued is None else None
    tr, te, _, _, start, end = a["split"]
    scale = a["scale"]
    thr = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / scale
    blocks = np.zeros((3, *base.shape))
    ranks = np.zeros((3, 7, len(p) + 1), np.int64)
    for k, b in enumerate(a["anchors"]):
        if smoke and k not in [0, 1, 29, 30, len(origins) - 1]:
            continue
        origin = origins[k]
        idx = origin + np.arange(336)
        t = idx.clip(max=end - 1)
        valid = (idx >= start) & (idx < end) & (a["clock"][t] == a["clock"][origin - 1])
        obs = np.where(valid[:, None] & a["ok"][origin], a["y"][t], np.nan) / scale
        q, levels = forecast(a, key, b, replay, offset) if issued is None else issued(k)
        np.testing.assert_array_equal(levels, p)
        result = score_conditional(q, p, obs.T, thr, origin % 48, curves[labels[k]], ranks)
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[0, :, :, 0], updates[k].sum((2, 3)))
        blocks[:, ids[k]] += result
    if not smoke:
        np.testing.assert_array_equal(blocks[0, ..., 0], base[..., 0])
        for x in blocks:
            np.testing.assert_allclose(x[:2], base[:2], rtol=1e-6, atol=1e-6)
        assert np.all(ranks.sum((1, 2)) == base[..., 0].sum())
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(
            tmp,
            levels=p,
            anchors=a["anchors"],
            offset=offset,
            split=a["split"],
            fields=FIELDS,
            methods=NAMES,
            blocks=blocks,
            ranks=ranks,
            epochs=labels,
            mature_blocks=support,
        )
        tmp.replace(path)
    print(
        key,
        "smoke" if smoke else "complete",
        int(blocks[0, ..., 0].sum()),
        round(time.monotonic() - started, 1),
    )


if __name__ == "__main__":
    import argparse
    import os

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    evaluate_learned(**vars(parser.parse_args()))
