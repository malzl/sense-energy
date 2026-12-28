"""Test scores of the chosen TimeXer for one or more input sets. One pass, after tuning.

    python evaluate.py history calendar temperature solar

The forecast averages the quantiles of three networks that differ only in their
random seed. The scores of each network are kept to show how far they differ.
"""

import argparse
import json
import os
from functools import partial

import numpy as np
import torch
from data import HOURS, PRIVATE, SETS, Panel
from fit import SEEDS, build, chosen, label, predict
from testscore import SCORES, run, week


def networks(inputs, panel):
    c = chosen()
    nets = []
    for seed in SEEDS:
        net = build(inputs, c, len(panel.levels))
        path = PRIVATE / "runs" / f"{label(inputs, dict(c, seed=seed))}.pt"
        net.load_state_dict(torch.load(path, weights_only=True))
        nets.append(net.to(panel.device).eval())
    return nets, c["weeks"] * 336


@torch.no_grad()
def forecast(nets, b, *, panel, inputs, lookback):
    u = torch.full((77,), b, device=panel.device)
    j = torch.arange(77, device=panel.device)
    q = [predict(n, panel, inputs, lookback, u, j).sort(-1).values.clamp(min=0) for n in nets]
    return torch.stack(q).mean(0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", choices=list(SETS))
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    panel = Panel()
    for inputs in args.inputs:
        nets, lookback = networks(inputs, panel)
        issue = partial(forecast, panel=panel, inputs=inputs, lookback=lookback)
        single = [week(run("", panel.a, partial(issue, [n]), save=False)) for n in nets]
        t = run(f"timexer_{inputs}", panel.a, partial(issue, nets))
        out = dict(inputs=inputs, average=week(t), networks=single)
        (SCORES / f"timexer_{inputs}.json").write_text(json.dumps(out, indent=1))
        print(inputs, out["average"], [s["crps"] for s in single], flush=True)
    assert HOURS == 336 and np.isfinite(t).all()


if __name__ == "__main__":
    main()
