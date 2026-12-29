"""Forecasts with all five weather variables for the scenarios of rich_weather.py. Same issues, readings, calendar and
settings as the comparison; no model is trained on scenario weather.

    python run_rich.py MODEL SCENARIO[:every] ... [--minutes 60]

MODEL: lightgbm, lightgbm_chosen, regression, timexer, chronos2, base, large; lightgbm_trust and timexer_trust predict each site with a fit
that left out its trust, lightgbm_all is the reference for lightgbm_trust (one fit, pooled errors). "every" takes each n-th daily issue; "3s" each third issue of
June to August, "3w" of December to February, "2c" of February and March. NAME@sun takes only the irradiance from the
scenario, NAME@-temp everything but the temperature. One file per issue, so runs can resume.
Exit code 75: time limit reached, work remains.
"""

import argparse
import os
import sys
import time

import numpy as np
from run_scenarios import HOURS, summary
from scenario_base import RAM, ROOT, panel

# As in rich_weather.py, which needs packages that the Chronos environment does not have.
FIELDS = ["temp", "sun_mean", "humidity_mean", "wind_mean", "rain_mean"]
OUT = RAM / "rich"
SEASON = {"s": (6, 7, 8), "w": (12, 1, 2), "c": (2, 3)}
sys.path.insert(0, str(ROOT / "code/scripts/hospital_hierarchy"))


def weather(name):
    """ "s2026@temp" is the issued weather with only the temperature of s2026; "s2026@-temp" has all but the temperature."""
    name, _, only = name.partition("@")
    with np.load(OUT / f"{name}.npz") as z:
        W = {k: z[k] for k in FIELDS}
    if only:
        with np.load(OUT / "issued.npz") as z:
            keep = {k: z[k] for k in FIELDS}
        swap = [k for k in FIELDS if (k.split("_")[0] == only.lstrip("-")) != only.startswith("-")]
        assert len(swap) in (1, 4), only
        W = {k: (W if k in swap else keep)[k] for k in FIELDS}
    return W


def chronos(model):
    import torch
    from forecast_nodes import key_of
    from frozen import SPECS, get_model, infer, setup

    torch.set_num_threads(1)
    key = key_of(model, "rich")
    a = setup(key)
    assert set(a["cov"]) == set(FIELDS)
    m = get_model(SPECS[key][0])

    def forecast(b, W):
        a["cov"] = W
        q, daily = infer(m, a, key, b)
        extra = (
            {}
            if daily is None
            else dict(daily=(daily / a["scale"][:, None, None, None]).astype("f2"))
        )
        return q[:, :HOURS] / a["scale"][:, None, None], extra

    return a, np.asarray(m.quantiles, float), forecast


def lightgbm(model):
    from fitted_nodes import rich_design
    from grid import P
    from models import Fit, dataset

    rich_design()
    a = dataset(long=True)
    fit = Fit(
        a,
        {"lightgbm": "rich", "lightgbm_all": "all_0_rich", "lightgbm_trust": "trust_0_rich"}[model],
        deadline=None,
    )
    w, ifs = dict(a["w"]), dict(a["ifs"])

    def forecast(b, W):
        a["w"], a["ifs"] = dict(w, temp=W["temp"]), dict(ifs, **W)
        return fit.forecast(b, [0])[0][:, :HOURS], {}

    return a, P, forecast


def lightgbm_chosen(_):
    """LightGBM with the settings chosen on February and March 2025 (stronger_baselines.py)."""
    from grid import P
    from stronger_baselines import Trees, data

    a = data()
    fit = Trees(a, "rich")
    w, ifs = dict(a["w"]), dict(a["ifs"])

    def forecast(b, W):
        a["w"], a["ifs"] = dict(w, temp=W["temp"]), dict(ifs, **W)
        return fit.forecast(b)[0][:, :HOURS], {}

    return a, P, forecast


def regression(_):
    from grid import P
    from models import dataset
    from rich_regression import RichRegression

    a = dataset(long=True)
    fit = RichRegression(a)
    w, ifs = dict(a["w"]), dict(a["ifs"])

    def forecast(b, W):
        a["w"], a["ifs"] = dict(w, temp=W["temp"]), dict(ifs, **W)
        return fit.forecast(b, [0])[0][:, :HOURS], {}

    return a, P, forecast


def timexer(_):
    import fit
    import torch
    from fitted_nodes import WEATHER, networks
    from fitted_nodes import panel as inputs
    from grid import P

    torch.set_num_threads(2)
    p, _ = inputs(False, os.environ.get("TIMEXER_DEVICE", "cpu"))
    nets, lookback = networks(p, "sites", "rich", train=False)
    last = {}

    @torch.no_grad()
    def forecast(b, W):
        if last.get("W") is not W:
            p.wx = {
                k: torch.as_tensor((W[k] - m) / s, device=p.device).float()
                for k, (m, s) in WEATHER.items()
            }
            last["W"] = W
        u, j = torch.full((77,), b, device=p.device), torch.arange(77, device=p.device)
        q = [fit.predict(n, p, "rich", lookback, u, j).sort(-1).values.clamp(min=0) for n in nets]  # noqa: PD011
        return torch.stack(q).mean(0).float().cpu().numpy(), {}

    return p.a, P, forecast


def timexer_trust(_):
    """Each site from the three networks that were fitted without its trust (unseen_fit.py)."""
    import pandas as pd
    import torch
    from fitted_nodes import WEATHER
    from fitted_nodes import panel as inputs
    from grid import P
    from unseen_fit import FOLDER, fit

    torch.set_num_threads(2)
    p, _ = inputs(False, os.environ.get("TIMEXER_DEVICE", "cpu"))
    c, nets, last = fit.chosen(), {}, {}
    trust = torch.as_tensor(pd.factorize(p.a["trust"])[0], device=p.device)
    for k in range(18):
        for seed in fit.SEEDS:
            net = fit.build("rich", c, len(p.levels))
            net.load_state_dict(
                torch.load(
                    FOLDER / f"t{k}" / f"{fit.label('rich', dict(c, seed=seed))}.pt",
                    weights_only=True,
                )
            )
            nets.setdefault(k, []).append(net.to(p.device).eval())

    @torch.no_grad()
    def forecast(b, W):
        if last.get("W") is not W:
            p.wx = {
                k: torch.as_tensor((W[k] - m) / s, device=p.device).float()
                for k, (m, s) in WEATHER.items()
            }
            last["W"] = W
        out = torch.full((77, HOURS, len(P)), torch.nan, device=p.device)
        for k, group in nets.items():
            j = torch.nonzero(trust == k)[:, 0]
            u = torch.full_like(j, b)
            out[j] = (
                torch.stack(
                    [
                        fit.predict(n, p, "rich", c["weeks"] * 336, u, j)  # noqa: PD011
                        .sort(-1)
                        .values.clamp(min=0)
                        for n in group
                    ]
                )
                .mean(0)
                .float()
            )  # noqa: PD011
        assert torch.isfinite(out).all()
        return out.cpu().numpy(), {}

    return p.a, P, forecast


def chosen(a, every):
    season = every[-1:] if every[-1:] in SEASON else ""
    b = a["anchors"][:: int(every.rstrip("swc") or 1)] if every else a["anchors"]
    return b[np.isin(a["month"][b], SEASON[season])] if season else b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--minutes", type=float, default=1e9)
    args = parser.parse_args()
    os.umask(0o077)
    tic, a0, plan = time.time(), panel(), []
    for v in args.scenarios:
        name, _, every = v.partition(":")
        folder = RAM / "runs" / f"{args.model}_rich" / name
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        todo = [int(b) for b in chosen(a0, every) if not (folder / f"{b}.npz").exists()]
        if todo:
            plan.append((name, folder, todo))
    if not plan:
        print("nothing left", args.model, flush=True)
        return 0
    make = dict(
        lightgbm=lightgbm,
        lightgbm_chosen=lightgbm_chosen,
        lightgbm_all=lightgbm,
        lightgbm_trust=lightgbm,
        regression=regression,
        timexer=timexer,
        timexer_trust=timexer_trust,
    ).get(args.model, chronos)
    a, levels, forecast = make(args.model)
    np.testing.assert_array_equal(a["anchors"], a0["anchors"])
    print(args.model, "ready", round(time.time() - tic), "s", flush=True)
    for name, folder, todo in plan:
        W = weather(name)
        for i, b in enumerate(todo):
            if time.time() - tic > 60 * args.minutes:
                return 75
            if (folder / f"{b}.npz").exists():  # two selections can share an issue
                continue
            q, extra = forecast(b, W)
            q = np.asarray(q, float)
            assert q.shape == (77, HOURS, len(levels))
            tmp = folder / f"{b}.part.npz"
            np.savez(
                tmp,
                **summary(a, b, q, np.asarray(levels, float), name in ("issued", "realised")),
                **extra,
            )
            tmp.replace(folder / f"{b}.npz")
            if i in (0, 9) or i == len(todo) - 1:
                print(
                    time.strftime("%H:%M"),
                    args.model,
                    name,
                    i + 1,
                    len(todo),
                    round(time.time() - tic),
                    "s",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
