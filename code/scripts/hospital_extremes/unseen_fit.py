"""TimeXer without one trust at a time: 18 trusts, three seeds, temperature forecast or all five weather variables ("rich").

    python unseen_fit.py [--inputs rich] [--part I N] [--minutes 12]      exit code 75: time limit reached, work remains
    python unseen_fit.py --check             two steps for one trust on the CPU

Settings, estimation and validation periods and seeds are those of hospital_transformer/fit.py. Readings of the trust
are removed from the training pool and from the validation score that stops the training. At the time of issue, the model
still receives the recent readings of the hospital, as it would in use.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scenario_base import RAM

sys.path[:0] = [
    str(Path(__file__).parents[1] / d) for d in ("hospital_transformer", "hospital_hierarchy")
]
import fit  # noqa: E402
from data import Panel  # noqa: E402

FOLDER = RAM / "unseen/timexer"
INPUTS = ("temperature", "rich")


@torch.no_grad()
def validate(net, panel, inputs, lookback, cases, stop):
    """fit.validate, with the mean over the sites that are present."""
    net.eval()
    total = torch.zeros(77, 2, dtype=torch.float64, device=panel.device)
    for u, j in zip(cases[0].split(1024), cases[1].split(1024), strict=True):
        q = fit.predict(net, panel, inputs, lookback, u, j).sort(-1).values.clamp(min=0)  # noqa: PD011
        loss, ok = fit.pinball(q, panel.target(u, j, stop), panel)
        total.index_add_(0, j, torch.stack([ok.sum(1), (loss * ok).sum(1)], 1).double())
    total = total[total[:, 0] > 0]
    return 100 * (total[:, 1] / total[:, 0]).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=1e9)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--inputs", choices=INPUTS, default="temperature")
    parser.add_argument(
        "--part", type=int, nargs=2, default=[0, 1], help="trusts k with k % N == I"
    )
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    tic = time.time()
    device = "cpu" if args.check else "cuda"
    if args.inputs == "rich":
        from fitted_nodes import panel as rich_panel

        panel, _ = rich_panel(False, device)
    else:
        panel = Panel(device)
    fit.validate = validate
    full = panel.a["ok"]
    trust = pd.factorize(panel.a["trust"])[0]
    assert trust.max() == 17
    c = fit.chosen()
    folder = FOLDER.parent / "check" if args.check else FOLDER
    for seed in fit.SEEDS[: 1 if args.check else None]:
        for k in range(args.part[0], 1 if args.check else 18, args.part[1]):
            out = folder / f"t{k}"
            out.mkdir(parents=True, exist_ok=True, mode=0o700)
            s = dict(c, seed=seed)
            if (out / f"{fit.label(args.inputs, s)}.json").exists():
                continue
            if time.time() - tic > 60 * args.minutes:
                return 75
            ok = full.copy()
            ok[:, trust == k] = False
            panel.a["ok"] = ok
            assert ok.any(0).sum() == (trust != k).sum()
            print("without trust", k, flush=True)
            r = fit.train(
                panel,
                args.inputs,
                dict(s, steps=2, batch=8) if args.check else s,
                out,
                rounds=1 if args.check else fit.ROUNDS,
            )
            assert np.isfinite(r["validation_crps_pct"])
    panel.a["ok"] = full
    print("all fits done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
