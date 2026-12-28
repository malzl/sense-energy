"""Generate path controls for the local synthetic experiment only."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from baselines import paths
from baselines_extra import save as save_npy
from baselines_full import save as save_npz
from panel import RESULT


def main():
    os.umask(0o077)
    with np.load(RESULT / "base/synthetic.npz", allow_pickle=False) as f:
        ctx, q, qd, levels, a, m, al = (
            f[k] for k in ["ctx", "q", "qd", "levels", "agg", "masks", "agg_levels"]
        )
        assert int(f["gap"]) == 0 and len(f["kind"]) == len(ctx)
    n = len(ctx)
    assert ctx.shape == (n, 384) and q.shape == qd.shape == (n, 48, len(levels))
    seed = int.from_bytes(hashlib.sha256(b"synthetic").digest()[:4], "little")
    methods = ["asktwice", "baron", "asktwice_rank", "baron_rank", "daily_extrema", "implied_ar"]
    arr = {key: np.empty((n, 32, 48), dtype=np.float32) for key in methods}

    def batch(i):
        s = slice(i, i + 64)
        out = paths(
            ctx[s], q[s], qd[s], levels, a[s], m, al, n=32, seed=[729, seed, i], methods=methods
        )
        for key in methods:
            arr[key][s] = out[key]
        shared = np.sort(arr["asktwice_rank"][s], 1)
        for key in ["baron_rank", "implied_ar"]:
            np.testing.assert_array_equal(shared, np.sort(arr[key][s], 1))

    with ThreadPoolExecutor(max_workers=4) as threads:
        list(threads.map(batch, range(0, n, 64)))
    assert all(np.isfinite(v).all() for v in arr.values())
    save_npy(RESULT / "implied/base/synthetic.npy", arr.pop("implied_ar"))
    save_npz(RESULT / "controls/base/synthetic.npz", **arr)
    print("Synthetic controls verified", n)


if __name__ == "__main__":
    main()
