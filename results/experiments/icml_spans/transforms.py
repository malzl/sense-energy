"""Two cumulative sums instead of a dense containment matrix, on CPU with NumPy."""

import csv
import time
from pathlib import Path

import numpy as np


class Zeta:
    """With length k+1 and start i, the right endpoint is e=i+k."""

    def __init__(self, T, H):
        self.T = T
        self.H = H
        assert 1 <= H < T
        length = np.arange(H)[:, None]
        col = np.arange(T)[None, :]
        self.valid = col + length < T
        self.end = (col + length) % T
        self.start = (col - length) % T
        self.left = col >= length

    def rotate(self, z):
        return np.take_along_axis(z, np.broadcast_to(self.start, z.shape), axis=-1) * self.left

    def undo(self, z):
        return np.take_along_axis(z, np.broadcast_to(self.end, z.shape), axis=-1) * self.valid

    def forward(self, f):
        g = f[..., :-1].reshape(*f.shape[:-1], self.H, self.T) * self.valid
        a = self.undo(self.rotate(g.cumsum(-2)).cumsum(-2))
        return np.concatenate(
            [a.reshape(*f.shape[:-1], -1), f[..., -1:] + g.sum((-1, -2))[..., None]], axis=-1
        )

    def backward(self, g):
        def rev(a):
            return a[..., ::-1, :].cumsum(-2)[..., ::-1, :]

        a = g[..., :-1].reshape(*g.shape[:-1], self.H, self.T)
        v = rev(self.undo(rev(self.rotate(a)))) + g[..., -1:, None]
        return np.concatenate([(v * self.valid).reshape(*g.shape[:-1], -1), g[..., -1:]], axis=-1)

    def dense(self):
        left = np.tile(np.arange(self.T), self.H)
        right = left + np.repeat(np.arange(self.H), self.T)
        valid = right < self.T
        m = np.zeros((len(left) + 1, len(left) + 1), np.float64)
        m[:-1, :-1] = (
            (left[:, None] >= left[None, :])
            & (right[:, None] <= right[None, :])
            & valid[:, None]
            & valid[None, :]
        )
        m[:, -1] = np.r_[valid, True]
        return m

    def chain(self, h):
        # Last two axes are ordered bands and padded states
        a = np.exp(h - np.max(h, axis=-1, keepdims=True))
        a[..., :-1] *= self.valid.ravel()

        def norm(v):
            return v / v.sum(-1, keepdims=True)

        f = [norm(a[..., 0, :])]
        for k in range(1, h.shape[-2]):
            f.append(norm(a[..., k, :] * self.forward(f[-1])))
        b = np.ones_like(f[-1])
        marg = [f[-1]]
        for k in reversed(range(h.shape[-2] - 1)):
            b = norm(self.backward(b * a[..., k + 1, :]))
            marg.append(norm(f[k] * b))
        return np.stack(marg[::-1], axis=-2)


def run():
    rng = np.random.default_rng(413)
    for T in range(2, 25):
        for H in range(1, T):
            z = Zeta(T, H)
            x = rng.random((8, T * H + 1))
            dense = z.dense()
            np.testing.assert_allclose(z.forward(x), x @ dense, atol=1.0e-10)
            np.testing.assert_allclose(z.backward(x), x @ dense.T, atol=1.0e-10)
    import torch
    from peak_spans import Nested

    torch.manual_seed(413)
    torch.set_num_threads(1)
    net = Nested(2).double()
    a = torch.randn(17, 2, 48, dtype=torch.float64)
    with torch.inference_mode():
        _, h = net.distribution(a, False)
        p = net.distribution(a, True)
    np.testing.assert_allclose(p.numpy(), Zeta(48, 12).chain(h.numpy()), atol=1e-12)
    print("All 276 grid shapes and nested probabilities verified", flush=True)
    rows = []
    for T, H in [(24, 6), (48, 12), (96, 24), (192, 48), (384, 96), (768, 192)]:
        z = Zeta(T, H)
        x = rng.random((16, T * H + 1))
        x[:, :-1] *= z.valid.ravel()
        funcs = {"sums": lambda z=z, x=x: z.forward(x)}
        if T <= 192:
            dense = z.dense()
            funcs["dense"] = lambda x=x, dense=dense: x @ dense
            np.testing.assert_allclose(z.forward(x), x @ dense, atol=1.0e-9)
        for name, f in funcs.items():
            f()
            times = []
            for _ in range(31):
                start = time.perf_counter_ns()
                f()
                times.append((time.perf_counter_ns() - start) / 1e6)
            rows.append(
                dict(
                    T=T,
                    H=H,
                    method=name,
                    states=x.shape[-1],
                    median_ms=np.median(times),
                    q25=np.quantile(times, 0.25),
                    q75=np.quantile(times, 0.75),
                    batch=16,
                )
            )
            print(rows[-1], flush=True)
    with open(Path(__file__).parent / "summaries" / "complexity.csv", "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
