"""Refit the original reference rules and KDE without modifying their archives."""

import argparse
import json
from pathlib import Path

import common
import kde
import numpy as np
import references

dest = Path(__file__).parent / "private/classic"
dest.mkdir(exist_ok=True, parents=True)


def verify(model, lead, q):
    v = np.maximum(np.sort(q.astype("float32"), axis=-1), 0)
    np.testing.assert_array_equal(v, np.load(common.OUT / f"forecasts/d{lead:02d}/{model}.npy"))
    print("MATCH", model, lead, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--leads", type=int, nargs="+", default=list(common.LEADS))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--fixed-grid",
        action="store_true",
        help="Recompute all test predictions with original validation settings",
    )
    args = parser.parse_args()
    shard = dest / ("-".join(map(str, args.leads)))
    shard.mkdir(exist_ok=True)
    references.OUT = kde.OUT = shard
    references.save_forecast = kde.save_forecast = verify
    if args.fixed_grid:
        kde.numba.set_num_threads(args.threads)
        a, _ = common.load_panel()
        U, types = kde.prepare(a)
        prev = json.loads((common.OUT / "kde.json").read_text())
        for lead in args.leads:
            key = f"d{lead:02d}"
            test = references.split(common.load_cases(lead), "test")
            q, flags, gaps = kde.forecast(
                test, a, U, types, [prev[key][v]["selected"] for v in kde.VARIANTS]
            )
            assert gaps == 0
            for v, model in enumerate(kde.VARIANTS):
                verify(model, lead, q[:, v])
            (dest / f"{key}_replay.json").write_text(
                json.dumps({v: prev[key][v]["selected"] for v in kde.VARIANTS}, indent=2)
            )
    else:
        if 1 in args.leads:
            references.main()
        kde.run(args.leads, args.threads, False)
