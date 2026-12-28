"""Numerical checks and simulations for joint reconciliation of sums and peaks.

Run after training path_model.py. This program requires no external forecasts.
For each horizon, clean and shift share all simulated shocks. In shift the
aggregate supplier error scale at the final origin is multiplied by eight.
In tails the shared residual has a random Student-like scale instead.

The CSV reports arithmetic mean CRPS in the original simulated units. Within
each regime and horizon, gain is 100 (1 - learned / named method). The 95%
interval uses the paired influence function for the log ratio of means. These
conditional Monte Carlo intervals do not describe transfer to other domains.
"""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)

import numpy as np
import pandas as pd
import torch
from experiments import crps, primary, run
from path_model import HERE, load, sample_prior, stats

N = 8
M = (8, 24, 48)
MODES = ("clean", "tails", "shift")
CASES, BATCH = 2048, 256


def data(rng, b, m, mode):
    a, mask, available, target = sample_prior(rng, b, N, m, mode)
    assert mask[0].all() and available.all()
    return (
        a.numpy().astype(float),
        mask.numpy().astype(float),
        available.numpy(),
        target.numpy().astype(float),
    )


def check(nets):
    torch.manual_seed(16721)
    rng = np.random.default_rng(16721)
    worst = {}
    for m in M:
        z, mask, present, y = data(rng, 32, m, "clean")
        r = len(mask)
        cols = np.arange(m + 2 * r)
        shift = np.r_[np.ones(m), mask.sum(1), np.ones(r)]
        # Column checks use nontrivial masks for both aggregate types.
        present[m:] = rng.random(2 * r) > 0.35
        assert (~present[m:]).any()

        def network(v, matrix, keep):
            d = run(v, matrix, keep, nets, True)
            return np.stack([d[f"Seed {i + 1}"] for i in range(len(nets))])

        a = network(z, mask, present)
        assert np.isfinite(a).all()
        scale = np.std(z[:, :, :m], axis=(1, 2))[None, :, None, None]

        def verify(key, value, a=a, scale=scale, m=m):
            err = np.max(np.abs(value - a) / scale)
            assert err < 2e-5, (key, m, err)
            worst[key] = max(worst.get(key, 0), float(err))

        p = rng.permutation(m)
        verify(
            "nodes", network(z[:, :, np.r_[p, cols[m:]]], mask[:, p], present)[..., np.argsort(p)]
        )
        q = rng.permutation(r)
        reorder = np.r_[cols[:m], m + q, m + r + q]
        verify("summaries", network(z[:, :, reorder], mask[q], present[reorder]))
        verify("scale", network(z * 7.3, mask, present) / 7.3)
        verify("shift", network(z - 4.1 * shift, mask, present) + 4.1)
        hidden = z.copy()
        hidden[:, :, ~present] = np.nan
        verify("masked", network(hidden, mask, present))
        # Draw order encodes historical time. Permuting these rows is not a symmetry.
        pred = a.mean(0)
        full = stats(torch.tensor(pred), torch.tensor(mask)).numpy()
        np.testing.assert_allclose(full[:, :, m : m + r], pred @ mask.T)
        for i, row in enumerate(mask):
            np.testing.assert_array_equal(
                full[:, :, m + r + i], pred[:, :, row.astype(bool)].max(-1)
            )
        forecasts = primary(pred)
        truth = primary(y)
        term1 = np.abs(forecasts - truth[:, None]).mean(1)
        term2 = np.abs(forecasts[:, :, None] - forecasts[:, None, :]).mean((1, 2))
        np.testing.assert_allclose(crps(forecasts, truth), term1 - 0.5 * term2, atol=1e-12)
    print("Maximum errors in within-case standard deviations", worst, flush=True)


def simulate(m, mode, nets):
    seed = 81143 + m
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    chunks = {}
    for pos in range(0, CASES, BATCH):
        z, mask, present, y = data(rng, min(BATCH, CASES - pos), m, mode)
        paths = run(z, mask, present, nets, True)
        values = {k: primary(x) for k, x in paths.items()}
        direct = np.concatenate(
            (z[:, :, :m], z[:, :, m : m + 1] / m, z[:, :, m + len(mask) : m + len(mask) + 1]),
            axis=-1,
        )
        values["Direct"] = direct
        for k, v in values.items():
            score = crps(v, primary(y))
            parts = np.column_stack((score[:, :m].mean(1), score[:, m:]))
            chunks.setdefault(k, []).append(np.column_stack((parts.mean(1), parts)))
    scores = {k: np.concatenate(v) for k, v in chunks.items()}
    learned = scores["Learned"]
    a = learned.mean(0)
    for k, value in scores.items():
        assert value.shape == (CASES, 4)
        assert np.isfinite(value).all() and np.min(value) >= -1e-10
        b = value.mean(0)
        delta = np.log(a / b)
        half = 1.96 * (learned / a - value / b).std(axis=0, ddof=1) / np.sqrt(CASES)
        for i, metric in enumerate(("combined", "step", "sum", "peak")):
            yield dict(
                mode=mode,
                horizon=m,
                history=N,
                cases=CASES,
                seed=seed,
                metric=metric,
                method=k,
                crps=b[i],
                relative_to_BU=100 * b[i] / scores["Bottom up"][:, i].mean(),
                gain=100 * (1 - a[i] / b[i]),
                lo=100 * (1 - np.exp(delta[i] + half[i])),
                hi=100 * (1 - np.exp(delta[i] - half[i])),
            )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    nets = load()
    check(nets)
    rows = []
    for m in M:
        for mode in MODES:
            rows.extend(simulate(m, mode, nets))
            print(m, mode, "complete", flush=True)
    scores = pd.DataFrame(rows)
    # With common draws, the change in aggregate errors leaves bottom forecasts unchanged.
    bottom = scores[scores.method == "Bottom up"].pivot(
        index=["horizon", "metric"], columns="mode", values="crps"
    )
    np.testing.assert_array_equal(bottom["clean"], bottom["shift"])
    scores.to_csv(HERE / "synthetic.csv", index=False, float_format="%.9g")
    for metric in ("combined", "peak"):
        print(metric)
        print(
            scores[scores.metric == metric]
            .pivot(index="method", columns=["mode", "horizon"], values="relative_to_BU")
            .round(2)
            .to_string()
        )


if __name__ == "__main__":
    main()
