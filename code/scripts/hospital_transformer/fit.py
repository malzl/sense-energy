"""Fit TimeXer across the 77 sites, choosing settings on February and March 2025.

    python fit.py check                     inputs, scorer and one short run
    python fit.py pilot history --rate 5e-4 one setting, to see how fast it learns
    python fit.py tune history              the grid for one input set
    python fit.py seeds history calendar    three seeds of the setting chosen on history

Estimation, validation and test periods, eligibility and scaling are those of
the benchmark. The setting chosen on meter history serves every input set, so that a
change in score reflects the added input. Nothing here reads a test reading: see `Panel.target(stop=...)`.
Each run writes one file and is skipped if that file exists, so the job can stop
and resume.
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
from data import HOME, HOURS, PRIVATE, SETS, Panel, check, daily_issues
from timexer import TimeXer

GRID = {"weeks": [2, 4, 8], "width": [128, 256], "rate": [1e-4, 5e-4], "dropout": [0.1, 0.3]}
FIXED = {"blocks": 2, "patch": 24, "batch": 512, "steps": 250}
ROUNDS, PATIENCE = 40, 10  # validation every 250 steps, stop after 10 checks without a gain
SEED = 20261222
SEEDS = [SEED, SEED + 1, SEED + 2]


def label(inputs, c):
    return "_".join(
        [inputs, f"{c['weeks']}w", f"d{c['width']}", f"b{c['blocks']}", f"lr{c['rate']:g}"]
        + [f"dr{c['dropout']:g}", f"s{c['seed']}"]
    )


def build(inputs, c, levels):
    return TimeXer(
        c["weeks"] * 336,
        HOURS,
        levels,
        SETS[inputs],
        patch=c["patch"],
        width=c["width"],
        blocks=c["blocks"],
        dropout=c["dropout"],
    )


def pinball(q, y, panel):
    """Twice the quantile loss, integrated over the levels: an approximate CRPS."""
    e = y[..., None] - q
    loss = 2 * (torch.maximum(panel.levels * e, (panel.levels - 1) * e) * panel.weight).sum(-1)
    return torch.nan_to_num(loss), torch.isfinite(y)


def predict(net, panel, inputs, lookback, u, j):
    with torch.autocast(panel.device, dtype=torch.bfloat16):
        q = net(panel.window(u, j, lookback), panel.external(u, j, lookback, inputs))
    return q


@torch.no_grad()
def validate(net, panel, inputs, lookback, cases, stop):
    net.eval()
    total = torch.zeros(77, 2, dtype=torch.float64, device=panel.device)
    for u, j in zip(cases[0].split(1024), cases[1].split(1024), strict=True):
        q = predict(net, panel, inputs, lookback, u, j).sort(-1).values.clamp(min=0)
        loss, ok = pinball(q, panel.target(u, j, stop), panel)
        total.index_add_(0, j, torch.stack([ok.sum(1), (loss * ok).sum(1)], 1).double())
    return 100 * (total[:, 1] / total[:, 0]).mean().item()


def train(panel, inputs, c, folder, rounds=ROUNDS):
    name = label(inputs, c)
    path = folder / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    a = panel.a
    tr, te, va, ve = a["split"][:4]
    torch.manual_seed(c["seed"])
    rng = torch.Generator(panel.device).manual_seed(c["seed"])
    lookback = c["weeks"] * 336
    net = build(inputs, c, len(panel.levels)).to(panel.device)
    opt = torch.optim.Adam(net.parameters(), lr=c["rate"], fused=True)
    # Issues at any half-hour of the estimation period, as for LightGBM.
    u, j = np.nonzero(a["ok"][tr : te - HOURS])
    pool = torch.as_tensor(np.stack([u + tr, j]), device=panel.device)
    b = daily_issues(a, va, ve)
    k, s = np.nonzero(a["ok"][b])
    cases = torch.as_tensor(np.stack([b[k], s]), device=panel.device)
    best, curve, tic = np.inf, [], time.time()
    for epoch in range(rounds):
        net.train()
        running = 0.0
        for _ in range(c["steps"]):
            pick = torch.randint(pool.shape[1], (c["batch"],), generator=rng, device=panel.device)
            uu, jj = pool[:, pick]
            loss, ok = pinball(
                predict(net, panel, inputs, lookback, uu, jj), panel.target(uu, jj, te), panel
            )
            loss = loss.sum() / ok.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            running += loss.detach()
        score = validate(net, panel, inputs, lookback, cases, ve)
        curve.append([100 * float(running) / c["steps"], score])
        if score < best:
            best, at = score, epoch + 1
            state = {n: v.detach().cpu().clone() for n, v in net.state_dict().items()}
        if epoch + 1 - at >= PATIENCE:
            break
    result = dict(
        c,
        inputs=inputs,
        name=name,
        validation_crps_pct=best,
        best_round=at,
        rounds=len(curve),
        curve=curve,
        parameters=sum(p.numel() for p in net.parameters()),
        minutes=(time.time() - tic) / 60,
    )
    tmp = folder / f"{name}.{os.getpid()}.part"
    torch.save(state, tmp)
    tmp.replace(folder / f"{name}.pt")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)
    print(
        time.strftime("%H:%M"),
        name,
        f"{best:.3f} at {at}/{len(curve)}, {result['minutes']:.1f} min,",
        f"{result['parameters']:,} parameters",
        flush=True,
    )
    return result


def grid():
    for values in itertools.product(*GRID.values()):
        yield dict(FIXED, **dict(zip(GRID, values, strict=True)), seed=SEED)


def chosen():
    """Lowest validation CRPS of the whole grid with meter history alone."""
    folder = PRIVATE / "runs"
    runs = [json.loads((folder / f"{label('history', c)}.json").read_text()) for c in grid()]
    best = min(runs, key=lambda r: r["validation_crps_pct"])
    return {k: best[k] for k in [*GRID, *FIXED]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["check", "pilot", "tune", "seeds"])
    parser.add_argument("inputs", nargs="*", choices=list(SETS), default=["history"])
    parser.add_argument("--rate", type=float, default=1e-4, help="pilot only")
    parser.add_argument("--part", type=int, nargs=2, default=[0, 1], help="take share i of n")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    folder = PRIVATE / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    panel = Panel()
    if args.task == "check":
        check(panel)
        trial = PRIVATE / "trial"
        trial.mkdir(exist_ok=True)
        for inputs in args.inputs:
            c = dict(FIXED, rate=1e-4, dropout=0.1, weeks=4, width=128, seed=1)
            train(panel, inputs, dict(c, steps=200), trial, rounds=3)
        print(round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", flush=True)
        return
    if args.task == "pilot":
        trial = PRIVATE / "pilot"
        trial.mkdir(exist_ok=True)
        for inputs in args.inputs:
            c = dict(FIXED, rate=args.rate, dropout=0.1, weeks=4, width=128, seed=1)
            train(panel, inputs, dict(c, steps=1000), trial, rounds=15)
        return
    for inputs in args.inputs:
        if args.task == "tune":
            for i, c in enumerate(grid()):
                if i % args.part[1] == args.part[0]:
                    train(panel, inputs, c, folder)
        else:
            for i, seed in enumerate(SEEDS):
                if i % args.part[1] == args.part[0]:
                    train(panel, inputs, dict(chosen(), seed=seed), folder)
    print("finished", args.task, args.inputs, args.part, flush=True)


if __name__ == "__main__":
    assert HOME.is_dir()
    main()
