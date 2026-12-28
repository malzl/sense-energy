"""Chronos forecasts for the sums in the hierarchy (trusts, regions, total, meters of sites with several meters).

    python forecast_nodes.py MODEL INPUTS [--minutes 60] [--issues test|val|both]

MODEL: large, base, chronos2. INPUTS: none, flag (calendar), temperature (calendar and temperature forecast), rich (all
weather variables). Same settings, history length, time of issue and lead times as for the sites (frozen.py). At test
issues only the series that are not a site are forecast, because the sites have their published forecasts. At
the daily issues of the validation period all series without a restored site forecast are run: these errors give
the dependence and the weights for the reconciliation. One file per issue, as a share of the mean demand of the node.
"""

import argparse
import os
import sys
import time

import numpy as np
from nodes import HOURS, RAM, expand, hierarchy, issues

import frozen  # noqa: E402 isort: skip

NAME = {"large": "", "base": "base", "chronos2": "chronos2"}
SITE = {("large", "none"): "large", ("base", "none"): "base", ("chronos2", "none"): "c2"}


def key_of(model, inputs):
    key = SITE.get((model, inputs), NAME[model] + inputs)
    if key not in frozen.SPECS:
        frozen.SPECS[key] = (model, 8192 if model == "chronos2" else 32768, inputs, "local")
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=list(NAME))
    p.add_argument("inputs", choices=["none", "flag", "temperature", "rich"])
    p.add_argument("--minutes", type=float, default=1e9)
    p.add_argument("--issues", default="both")
    p.add_argument("--series", type=int, default=32)
    args = p.parse_args()
    os.umask(0o077)
    import torch

    torch.set_num_threads(1)
    tic, key = time.time(), key_of(args.model, args.inputs)
    a = frozen.setup(key)
    h = hierarchy(a)
    n = expand(a, h)
    folder = RAM / "nodes" / f"{args.model}_{args.inputs}"
    folder.mkdir(parents=True, exist_ok=True)
    val, end = a["split"][2:4]
    plan = []
    for name, b in (("val", issues(a, val, end)), ("test", a["anchors"])):
        if args.issues in (name, "both"):
            for k in b:
                done = name == "test" or (RAM / "sites" / key / f"{k}.npz").exists()
                plan.append(
                    (int(k), np.flatnonzero(h["twin"] < 0) if done else np.arange(len(h["S"])))
                )
    plan = [x for x in plan if not (folder / f"{x[0]}.npz").exists()]
    if not plan:
        print("nothing left", args.model, args.inputs)
        return 0
    m = frozen.get_model(frozen.SPECS[key][0])
    if args.series != 32:
        old, k = frozen.batches, max(1, args.series // (1 + len(n["fields"])))
        frozen.batches = lambda g, _: old(g, k)
    print(
        args.model,
        args.inputs,
        len(plan),
        "issues, ready",
        round(time.time() - tic),
        "s",
        flush=True,
    )
    for i, (b, only) in enumerate(plan):
        if time.time() - tic > 60 * args.minutes:
            return 75
        only = only[np.isfinite(n["hist"][max(0, b - 100) : b][:, only]).any(0)]
        q, daily = frozen.infer(m, n, key, b, only=only)
        out = dict(q=(q[only, :HOURS] / n["scale"][only, None, None]).astype("f2"), nodes=only)
        if daily is not None:
            out["daily"] = (daily[only] / n["scale"][only, None, None, None]).astype("f2")
        tmp = folder / f"{b}.part.npz"
        np.savez(tmp, p=np.asarray(m.quantiles, float), **out)
        tmp.replace(folder / f"{b}.npz")
        if i in (0, 9) or i % 100 == 99 or i == len(plan) - 1:
            print(
                time.strftime("%H:%M"),
                args.model,
                args.inputs,
                i + 1,
                len(plan),
                round(time.time() - tic),
                "s",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
