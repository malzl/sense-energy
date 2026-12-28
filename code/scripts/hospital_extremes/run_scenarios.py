"""Forecasts of one model for changed weather forecasts. Same issues, inputs and splits as the comparison.

    python run_scenarios.py MODEL INPUTS VARIANT[:every] ... [--minutes 18]

MODEL is lightgbm, regression, timexer (CPU), chronos2, base or large (GPU). Hospitals that the model has not seen in training:
lightgbm_trust and timexer_trust predict each site with a fit that left out its trust. lightgbm_all is the reference for
lightgbm_trust: one fit for all sites and the same pooled error distribution. INPUTS is temperature or
solar (temperature and irradiance). Each issue writes one file and is skipped if that file exists, so the
job can stop and resume. Exit code 75 means that the time limit was reached and work remains.
"""

import argparse
import importlib.util
import os
import sys
import time
from functools import partial

import numpy as np
from scenario_base import HOURS, RAM, panel
from weather_inputs import variant

KEEP = [0.1, 0.5, 0.9, 0.99]
CHRONOS = {"chronos2": "chronos2", "base": "base", "large": ""}


def chronos(model, inputs):
    import torch
    from foundation import load as get_model
    from frozen import SPECS, infer, setup

    torch.set_num_threads(1)
    key = CHRONOS[model] + inputs
    a = setup(key)
    m = get_model(SPECS[key][0])
    levels = np.asarray(m.quantiles, float)

    def forecast(b, T, S):
        a["cov"]["temp"], a["cov"]["sun_mean"] = T, S
        q, _ = infer(m, a, key, b)
        return q[:, :HOURS] / a["scale"][:, None, None]

    return a, levels, forecast


def trees(model, inputs):
    from grid import P
    from models import Fit, dataset
    from week import attach

    a = dataset(long=True)
    if not a.get("long"):
        attach(a)
    if model.startswith("lightgbm"):
        arm = {"temperature": "control", "solar": "solar"}[inputs]
        fit = Fit(
            a,
            {"lightgbm": arm, "lightgbm_all": "all_0_" + arm, "lightgbm_trust": "trust_0_" + arm}[
                model
            ],
            deadline=None,
        )
    else:
        from temperature_regression import Regression

        fit = Regression(a)
    keep = dict(a["w"]), dict(a["ifs"])

    def forecast(b, T, S):
        a["w"] = dict(keep[0], temp=T)
        a["ifs"] = dict(keep[1], temp=T, sun_mean=S)
        return fit.forecast(b, [0])[0][:, :HOURS]

    return a, P, forecast


def timexer(model, inputs):
    import torch

    torch.set_num_threads(2)
    sys.path.insert(
        0, str(__import__("pathlib").Path(__file__).parents[1] / "hospital_transformer")
    )
    import evaluate
    from data import Panel

    device = os.environ.get("TIMEXER_DEVICE", "cpu")
    p = Panel(device)
    nets, lookback = evaluate.networks(inputs, p)
    last = {}

    def forecast(b, T, S):
        if last.get("T") is not T:
            p.wx["temp"] = torch.as_tensor((T - 10) / 6, device=device)
            p.wx["sun_mean"] = torch.as_tensor(S / 200, device=device)
            last["T"] = T
        return evaluate.forecast(nets, b, panel=p, inputs=inputs, lookback=lookback)

    from grid import P

    return p.a, P, forecast


def timexer_trust(model, inputs):
    """Each site from the three networks that were fitted without its trust (unseen_fit.py)."""
    import pandas as pd
    import torch
    from unseen_fit import FOLDER, INPUTS, fit

    assert inputs in INPUTS
    torch.set_num_threads(2)
    device = os.environ.get("TIMEXER_DEVICE", "cpu")
    from data import Panel
    from grid import P

    p, c = Panel(device), fit.chosen()
    trust = torch.as_tensor(pd.factorize(p.a["trust"])[0], device=device)
    nets = {}
    for k in range(18):
        for seed in fit.SEEDS:
            net = fit.build(inputs, c, len(p.levels))
            net.load_state_dict(
                torch.load(
                    FOLDER / f"t{k}" / f"{fit.label(inputs, dict(c, seed=seed))}.pt",
                    weights_only=True,
                )
            )
            nets.setdefault(k, []).append(net.to(device).eval())
    last = {}

    @torch.no_grad()
    def forecast(b, T, S):
        if last.get("T") is not T:
            p.wx["temp"] = torch.as_tensor((T - 10) / 6, device=device)
            last["T"] = T
        out = torch.full((77, HOURS, len(P)), torch.nan, device=device)
        for k, group in nets.items():
            j = torch.nonzero(trust == k)[:, 0]
            u = torch.full_like(j, b)
            out[j] = (
                torch.stack(
                    [
                        fit.predict(n, p, inputs, c["weeks"] * 336, u, j)  # noqa: PD011
                        .sort(-1)
                        .values.clamp(min=0)
                        for n in group
                    ]
                )
                .mean(0)
                .float()
            )  # noqa: PD011
        assert torch.isfinite(out).all()
        return out.cpu().numpy()

    return p.a, P, forecast


def summary(a, b, q, levels, scored):
    """Mean and four quantiles of each half-hour, as a share of the mean demand of the site."""
    width = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    out = dict(mean=(q @ width).astype("f4"))
    at = [int(np.abs(levels - p).argmin()) for p in KEEP]
    out["q"] = q[:, :, at].astype("f4")
    if scored and importlib.util.find_spec("numba") is None:
        out["full"] = q.astype(
            "f2"
        )  # the Chronos environment has no scorer: score_later.py does it
    elif scored:
        from cadence_scores import score_fresh

        z = np.concatenate([q, q[:, -1:].repeat(384 - HOURS, axis=1)], axis=1).astype("f")
        out["crps"] = score_fresh(a, b, z, levels)["crps"][:, :HOURS].astype("f4")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("inputs", choices=["temperature", "solar"])
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--minutes", type=float, default=1e9)
    args = parser.parse_args()
    os.umask(0o077)
    tic = time.time()
    a0 = panel()
    plan = []
    for v in args.variants:
        name, _, every = v.partition(":")
        # "2s" keeps every second issue of June to August, "2w" of December to February.
        season = every[-1:] if every[-1:] in ("s", "w") else ""
        b = a0["anchors"][:: int(every.rstrip("sw") or 1)] if every else a0["anchors"]
        month = a0["month"][b]
        if season:
            b = b[np.isin(month, (6, 7, 8) if season == "s" else (12, 1, 2))]
        folder = RAM / "runs" / f"{args.model}_{args.inputs}" / name
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        todo = [int(x) for x in b if not (folder / f"{x}.npz").exists()]
        if todo:
            plan.append((name, folder, todo))
    if not plan:
        print("nothing left", args.model, args.inputs, flush=True)
        return 0
    make = (
        chronos
        if args.model in CHRONOS
        else {"timexer": timexer, "timexer_trust": timexer_trust}.get(args.model, trees)
    )
    a, levels, forecast = make(args.model, args.inputs)
    np.testing.assert_array_equal(a["anchors"], a0["anchors"])
    print(args.model, args.inputs, "ready", round(time.time() - tic), "s", flush=True)
    for name, folder, todo in plan:
        T, S = variant(name, a0)
        for i, b in enumerate(todo):
            if time.time() - tic > 60 * args.minutes:
                return 75
            q = np.asarray(forecast(b, T, S), float)
            assert q.shape == (77, HOURS, len(levels))
            tmp = folder / f"{b}.part.npz"
            np.savez(
                tmp, **summary(a, b, q, np.asarray(levels, float), name in ("issued", "realised"))
            )
            tmp.replace(folder / f"{b}.npz")
            if i in (0, 9) or i == len(todo) - 1:
                print(
                    time.strftime("%H:%M"),
                    args.model,
                    args.inputs,
                    name,
                    i + 1,
                    len(todo),
                    round(time.time() - tic),
                    "s",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    assert partial
    sys.exit(main())
