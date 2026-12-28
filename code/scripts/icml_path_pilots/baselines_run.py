"""Generate control paths from local forecast files in the same item order.

The case-level outputs are private inputs to scoring, never part of a public release.
Run the script after forecast.py or use --wait to wait for its atomic writes.
"""

import argparse
import hashlib
import os
import time

import numpy as np
from baselines import paths
from panel import RESULT, inputs, sources

CONTROLS = ("asktwice", "baron", "asktwice_rank", "baron_rank")
CHUNK = 64
MEMBERS = 32


def compute(name, source, src, dest):
    d = inputs(source)
    ctx = d["ctx"]
    methods = list(CONTROLS)
    with np.load(src, allow_pickle=False) as f:
        assert np.array_equal(f["ids"], d["ids"])
        assert int(f["gap"]) == d["gap"]
        q, qd, levels = f["q"], f["qd"], f["levels"]
        assert q.shape == qd.shape == (*d["y"].shape, len(levels))
        kw = {}
        if name == "base":
            masks = f["masks"]
            whole = masks.all(1)
            assert whole.sum() == 1
            kw = dict(masks=masks[whole], agg_levels=f["agg_levels"])
            a = f["agg"][:, whole].copy()
            methods.append("daily_extrema")
    output = {k: np.empty((len(ctx), MEMBERS, q.shape[1]), np.float32) for k in methods}
    srcseed = int.from_bytes(hashlib.sha256(source.encode()).digest()[:4], "little")
    for lo in range(0, len(ctx), CHUNK):
        sl = slice(lo, lo + CHUNK)
        if name == "base":
            kw["agg"] = a[sl]
        result = paths(
            ctx[sl],
            q[sl],
            qd[sl],
            levels,
            **kw,
            n=MEMBERS,
            seed=[729, srcseed, lo],
            methods=methods,
        )
        assert set(result) == set(methods)
        for k, v in result.items():
            output[k][sl] = v
        assert np.array_equal(
            np.sort(output["asktwice_rank"][sl], 1), np.sort(output["baron_rank"][sl], 1)
        )
    assert all(np.isfinite(v).all() for v in output.values())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez(tmp, **output)
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base", "chronos2", "timestral"])
    parser.add_argument("--tasks", nargs="+", default=sources())
    parser.add_argument(
        "--wait", type=int, default=0, help="Seconds to wait for each missing file."
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    t0 = time.monotonic()
    for model in args.models:
        for source in args.tasks:
            src = RESULT / model / (source + ".npz")
            dest = RESULT / "controls" / model / src.name
            start = time.monotonic()
            while not src.is_file():
                if time.monotonic() - start >= args.wait:
                    raise FileNotFoundError(src)
                time.sleep(2)
            if (
                not args.force
                and dest.exists()
                and dest.stat().st_mtime_ns > src.stat().st_mtime_ns
            ):
                continue
            t = time.monotonic()
            compute(model, source, src, dest)
            print(
                model,
                source,
                round(time.monotonic() - t, 2),
                round(time.monotonic() - t0, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
