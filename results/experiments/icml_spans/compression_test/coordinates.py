"""Sharp H-coordinate construction (2 <= H < T), and top-k controls.

Run 'python coordinates.py' for exhaustive tests with no data, or
'python coordinates.py nhs' (etc.) for each existing test task. No private outputs.
"""

from pathlib import Path
import numpy as np
import sys, os, itertools

ROOT = Path(__file__).parent.resolve()
S = ROOT.parent
sys.path.insert(0, str(S))


def encode(x, h, limit):
    """x has shape (...,T). Periods are indexed from zero."""
    t = x.shape[-1]
    assert 2 <= h < t
    g = x.max(-1, keepdims=True) - x
    left = np.minimum.accumulate(g, -1)
    right = np.minimum.accumulate(g[..., ::-1], -1)[..., ::-1]
    empty = np.full_like(g[..., :1], limit, dtype=float)
    before = np.concatenate([empty, left[..., :-h]], -1)
    after = np.concatenate([right[..., h:], empty], -1)
    q = np.minimum(np.minimum(before, after).max(-1, keepdims=True), limit)
    pulse = np.maximum(q - np.maximum(left, right), 0.0)
    m = h - 1
    masses = [pulse[..., r::m].sum(-1) for r in range(m)]
    moment = (pulse * np.arange(t)).sum(-1)
    return np.stack(masses + [moment], axis=-1), pulse


def decode(code, t):
    """Move mass from index i to i+m until the first moment is attained."""
    m = code.shape[-1] - 1
    r = code[..., :m]
    z = (code[..., m] - (r * np.arange(m)).sum(-1)) / m
    out = np.zeros(code.shape[:-1] + (t,))
    out[..., :m] = r
    for i in range(t - m):
        a = np.minimum(np.maximum(0, z), out[..., i])
        out[..., i] -= a
        out[..., i + m] += a
        z -= a
    return out


def exact_small():
    count = 0
    for t in range(3, 10):
        x = np.array(list(itertools.product((0.0, 1.0, 3.0), repeat=t)))
        for h in range(2, t):
            for d in (0.5, 2.0, 4.0):
                code, z = encode(x, h, d)
                rebuilt = decode(code, t)
                assert code.shape[-1] == h
                assert np.array_equal(rebuilt, z)
                for k in range(1, h + 1):
                    for i in range(t - k + 1):
                        keep = (np.arange(t) < i) | (np.arange(t) >= i + k)

                        def benefit(v):
                            return np.minimum(d, v.max(1) - v[:, keep].max(1))

                        assert np.array_equal(benefit(x), benefit(rebuilt))
                        count += len(x)
    print("Capped gaps exactly reproduced in small cases:", count, flush=True)


def evaluate(task):
    import pandas as pd

    folder = S / "local" / task / "test"
    x = np.load(folder / "daily.npy", mmap_mode="r")
    y = np.load(folder / "y.npy", mmap_mode="r")
    t = x.shape[-1]
    h = t // 4
    os.environ["SPANS_SLOTS"] = str(t)
    from temporal_selection import values, configure
    from temporal_test import comparisons
    from score import K, policy

    configure()
    meta = pd.read_csv(folder / "index.csv")
    actual = values(y)
    methods = ["history", "coordinates"]
    lengths = sorted(set([1, 2, 4, 8, h]) & set(range(1, h + 1)))
    for k in lengths:
        methods.extend([f"floor_{k}", f"zero_{k}"])
    blocks = {name: {k: [] for k in K} for name in methods}
    maxerr = 0.0
    for i in range(0, len(x), 256):
        a = x[i : i + 256]
        enc, z = encode(a, h, 0.2)
        b = decode(enc, t)
        maxerr = max(maxerr, np.max(np.abs(b - z)))

        def record(name, w):
            for k, v in values(w).items():
                blocks[name][k].append(v)

        record("history", a)
        record("coordinates", b)
        order = np.argsort(-a, axis=-1, kind="stable")
        top = np.take_along_axis(a, order, axis=-1)
        for k in lengths:
            # At equal sizes, compare filling omitted cells with zero or the largest omitted value.
            sparse = np.zeros_like(a)
            np.put_along_axis(sparse, order[..., :k], top[..., :k], axis=-1)
            record(f"zero_{k}", sparse)
            record(f"floor_{k}", np.maximum(sparse - top[..., k : k + 1], 0))
    forecasts = {
        name: {k: np.concatenate(chunks) for k, chunks in table.items()}
        for name, table in blocks.items()
    }
    f = forecasts["history"]
    ref = policy(f, f)["nine"]
    results = {}
    diagnostics = []
    for name, p in forecasts.items():
        v = policy(p, actual)
        v["within_ensemble_regret"] = ref - policy(p, f)["nine"]
        v["max_abs_error"] = np.maximum.reduce([np.max(abs(p[j] - f[j]), axis=(1, 2)) for j in K])
        assert v["within_ensemble_regret"].min() > -1e-8
        if name in ["coordinates", f"floor_{h}"]:
            assert v["max_abs_error"].max() < 1e-10
            assert np.max(abs(v["nine"] - policy(f, actual)["nine"])) < 1e-7
        results[name] = v
        diagnostics.append(
            dict(
                task=task,
                method=name,
                paths=len(x) * 28,
                n_coordinates=h,
                max_abs_error=v["max_abs_error"].max(),
                max_decode_error=maxerr if name == "coordinates" else np.nan,
            )
        )
    tab = comparisons(task, meta, results, 14)
    out = ROOT / "controls"
    out.mkdir(exist_ok=True)
    tab.to_csv(out / f"{task}.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / f"check_{task}.csv", index=False)
    print(task, "largest coordinate reconstruction error", maxerr, flush=True)
    print(
        tab.query("metric=='nine'")[["method", "mean", "diff", "low", "high"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        evaluate(sys.argv[1])
    else:
        exact_small()
