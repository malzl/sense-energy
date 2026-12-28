"""Working copy of our own archived site forecasts of the comparison (read-only, checksum tested), as a share of the
mean demand of each site: 336 half-hours and all native levels. Kept in memory only.

    python restore_sites.py KEY[:val] ...     KEY as in frozen.SPECS; ":val" adds the issues of the validation period
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from nodes import HOURS, RAM, issues, load

from cadence_scores import path_for, score_fresh  # noqa: E402 isort: skip
from forecast_store import connect, restore  # noqa: E402 isort: skip


def main():
    os.umask(0o077)
    a = load("main")
    client, scope = connect()
    val, end = a["split"][2:4]

    def one(job):
        key, b = job
        path = RAM / "sites" / key / f"{b}.npz"
        if path.exists():
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        f = restore(client, scope, key, int(b), 0)
        assert int(f["origin"]) == b
        q = f["q"] / a["scale"][:, None, None]
        if b in a["anchors"][[0, 200]]:
            with np.load(path_for(key, b, 0)) as s:
                np.testing.assert_allclose(
                    score_fresh(a, int(b), q.astype("f"), f["p"])["crps"], s["crps"], rtol=1e-6
                )
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, q=q[:, :HOURS].astype("f2"), p=f["p"])
        tmp.replace(path)
        return 1

    for arg in sys.argv[1:]:
        key, _, more = arg.partition(":")
        b = np.r_[a["anchors"], issues(a, val, end)] if more else a["anchors"]
        with ThreadPoolExecutor(6) as pool:
            n = sum(pool.map(one, [(key, k) for k in b]))
        print(key, "restored", n, "of", len(b), flush=True)


if __name__ == "__main__":
    main()
