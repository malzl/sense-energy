"""Fresh simulations. A separate set of paths samples the true conditional law."""

import os

import numpy as np
from forecast import encode, load
from panel import RESULT

KINDS = ["switching", "sawtooth", "heavy_tail", "persistent"]


def simulate(kind, n, rng):
    # The oracle knows the process, its parameters and the last latent state.
    # Select one independent future for scoring. Never pass any future to a model.
    t, h = 384, 48
    b = np.arange(n)
    eps = rng.standard_normal((n, t))
    draws = rng.standard_normal((n, 33, h))
    if kind == "switching":
        freq = rng.uniform(0.012, 0.065, (n, 1))
        state = (rng.random((n, t)) < freq).cumsum(-1) % 2
        after = (state[:, None, -1:] + (rng.random((n, 33, h)) < freq[:, None]).cumsum(-1)) % 2
        x = 5 + 3 * state + 0.13 * eps
        f = 5 + 3 * after + 0.13 * draws
    elif kind == "sawtooth":
        # Phase jitter accumulates so the future reset time is uncertain.
        v = 1 / rng.uniform(17, 51, (n, 1))
        p = rng.random((n, 1)) + (v + 0.006 * eps).cumsum(-1)
        u = p[:, None, -1:] + (v[:, None] + 0.006 * draws).cumsum(-1)
        x = 3 + 3 * (p % 1) + rng.normal(0, 0.09, p.shape)
        f = 3 + 3 * (u % 1) + rng.normal(0, 0.09, u.shape)
    else:
        if kind == "heavy_tail":
            eps = rng.standard_t(3.2, (n, t))
            draws = rng.standard_t(3.2, (n, 33, h))
            phi = rng.uniform(-0.3, 0.8, (n, 1))
        else:
            phi = rng.uniform(0.982, 0.999, (n, 1))
        x = eps
        for i in range(1, t):
            x[:, i] += phi[:, 0] * x[:, i - 1]
        f = draws
        f[:, :, 0] += phi * x[:, -1:]
        for j in range(1, h):
            f[:, :, j] += phi * f[:, :, j - 1]
        x += 10
        f += 10
    return dict(
        ctx=x.astype("f"),
        y=f[:, 0].astype("f"),
        truth=f[:, 1:].astype("f"),
        kind=b * 0 + KINDS.index(kind),
    )


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    rng = np.random.default_rng(411172)
    packs = [simulate(k, 384, rng) for k in KINDS]
    data = {k: np.concatenate([p[k] for p in packs]) for k in packs[0]}
    n = len(data["y"])
    data.update(
        gap=0,
        ids=np.arange(n),
        se=np.abs(np.diff(data["ctx"], axis=1)).mean(1),
        tau=data["ctx"][:, -48:].max(1),
        window=data["kind"],
    )
    model, lev = load("base")
    z = encode("base", model, lev, data, False)
    dest = RESULT / "base/synthetic.npz"
    tmp = dest.with_suffix(".partial.npz")
    np.savez(tmp, **z, ctx=data["ctx"])
    tmp.replace(dest)
    print("Finished", n)


if __name__ == "__main__":
    main()
