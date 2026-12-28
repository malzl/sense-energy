"""Outcomes of decisions derived from full trajectory distributions. No action refits on test."""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "dependence"))
from joint_pool import *
from probes import energy
from variogram import variogram
from peak_spans import gap

SEEDS = (413, 103, 1709)


def payoff(paths, actual):
    # physical units relative to prior mean. Same energy, alternative durations.
    ys = []
    cs = []
    for hrs in (2, 4):
        k = hrs * actual.shape[-1] // 24
        cap = 0.4 / hrs
        ys.append(np.minimum(gap(actual, k), cap))
        cs.append(np.minimum(gap(paths, k), cap).mean(-2))
    return np.concatenate(ys, 1), np.concatenate(cs, 2)


def proposal(task, part, ref, ix):
    hist, alt, y = (load(task, part, k) for k in ("daily", "alt", "y"))
    gen = np.random.default_rng(413 if part == "train" else 1709)
    en = []
    vs = []
    gg = []
    preds = []
    obs = []
    for lo in range(0, len(ix), 256):
        pos = ix[lo : lo + 256]
        s = np.stack(list(candidates(hist[pos], alt[pos], gen)), axis=1)
        np.testing.assert_array_equal(
            np.sort(targets(s).transpose(0, 3, 1, 2), axis=-1), ref[lo : lo + 256]
        )
        b, d = payoff(s, y[pos])
        if part == "train":
            en.append(energy(s, y[pos]))
            vs.append(variogram(s, y[pos]))
            residual = d - b[:, None, :]
            gg.append((residual @ residual.transpose(0, 2, 1)) / b.shape[1])
        else:
            preds.append(d)
            obs.append(b)
    if part == "train":
        return tuple(np.concatenate(u) for u in (en, vs, gg))
    return np.concatenate(obs), np.concatenate(preds)


def choose(w, d, y, levels, b, z):
    expect = np.einsum("ij,ijk->ik", w, d)
    eq = np.isclose(expect, expect.max(1, keepdims=True), atol=1.0e-12, rtol=0.0)
    sim = (eq * y).sum(1) / eq.sum(1)
    out = {
        "reduction": 100 * sim,
        "oracle_loss": 100 * (y.max(1) - sim),
        "action_mse": 100 * ((expect - y) ** 2).mean(1),
    }
    for j, key in enumerate(KEYS):
        # For underage cost tau and overage cost 1-tau the optimum is the tau quantile.
        loss = []
        for i in range(0, len(z), 2048):
            sl = slice(i, i + 2048)
            mat = b[sl, j].reshape(len(b[sl]), -1)
            p = np.repeat(w[sl] / b.shape[-1], b.shape[-1], axis=1)
            ids = mat.argsort(1)
            cum = np.take_along_axis(p, ids, axis=1).cumsum(1)
            assert np.allclose(cum[:, -1], 1.0)
            ranks = np.stack([(cum < t - 1e-12).sum(1) for t in levels], axis=1)
            quant = np.take_along_axis(mat, np.take_along_axis(ids, ranks, axis=1), axis=1)
            diff = z[sl, j, None] - quant
            loss.append(np.maximum(diff * levels, diff * (levels - 1)))
        costs = np.vstack(loss)
        for k, r in enumerate(levels):
            out[f"{key}_cost_{int(100 * r)}"] = 100 * costs[:, k]
        out[key + "_mean_cost"] = 100 * costs.mean(1)
    return out


def run(task):
    configure()
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    allowed = fit_indices(task, pd.read_csv(LOCAL / task / "train/index.csv"))
    G, V, D = proposal(task, "train", a, allowed)
    y, d = proposal(task, "test", b, np.arange(len(z)))
    m = mass(train)

    def norm(S):
        return S / (m @ S[:, 0, 0])

    F = np.mean([norm(Q[:, j]) for j in range(3)], axis=0)
    joint = 0.5 * (norm(G) + norm(V))

    def fit(S):
        return np.mean([network(x, x1, S, m, seed) for seed in SEEDS], axis=0)

    laws = {
        "history": np.eye(len(PATS))[0][None, :].repeat(len(z), axis=0),
        "nested": fit(F),
        "direct": fit(joint),
        "separate": fit(norm(D)),
        "fixed": fit(norm(G)),
        "combined_actions": fit(0.5 * (norm(D) + F)),
    }
    results = {}
    for name, w in laws.items():
        scores = choose(w, d, y, np.array([0.50, 0.75, 0.90, 0.95]), b, z)
        scores["ramp_crps"] = 100 * np.einsum("ij,ijk,ik->i", w, R[:, 2], w)
        results[name] = scores
    mapper = {
        "nested": "adaptive",
        "direct": "energy_variogram_fit",
        "separate": "action_fit",
        "fixed": "energy_fit",
    }
    tab = comparisons(task, test, results, 14).replace({"method": mapper, "ref": mapper})
    tab["skill"] = (
        np.where(tab.metric == "reduction", -1, 1) * 100 * (1 - tab["mean"] / tab["ref_mean"])
    )
    check = tab.query('ref=="history" and metric=="ramp_crps"').set_index("method")
    ref = (
        pd.read_csv(ROOT.parent / "dependence" / (task + "_objectives.csv"))
        .query('ref=="history" and metric=="ramp"')
        .set_index("method")
    )
    for key in ("adaptive", "energy_variogram_fit", "energy_fit"):
        np.testing.assert_allclose(check.loc[key, "mean"], ref.loc[key, "mean"], rtol=1.0e-7)
    tab.to_csv(ROOT / (task + "_decisions.csv"), index=False)
    print(
        task,
        tab.query(
            'ref=="history" and metric in ("reduction","peak_mean_cost","ramp_mean_cost","total_mean_cost")'
        )
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
