# ruff: noqa: PD011 (torch sort, not pandas)
"""Trained models fitted again with the issued temperature corrected towards the 2 km model at each site (city heat), against the
same fit with the issued temperature. Rule C of the protocol (28 December 2026, 22:50 UTC). Periods, settings, samples and seeds are those of the comparison.

    python city_models.py fit lightgbm|regression|timexer temperature|rich issued|city [--draw K]     fit, forecasts and scores; TimeXer: TIMEXER_DEVICE=cuda
    python city_models.py compare     writes city_model_scores.csv
    python city_models.py draws       other training samples or seeds (fit ... --draw K): writes city_model_draws.csv

"rich" has the four other weather variables unchanged. The correction was learned on the estimation period only (temperature_paths.py).
TimeXer takes the settings and seeds of the comparison; its reference is fitted again in the same way.
"""

import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from run_scenarios import HOURS, summary
from scenario_base import GROUPS, HOME, RAM, ROOT, panel
from score_paths import difference

sys.path[:0] = [
    str(ROOT / "code/scripts" / d) for d in ("hospital_hierarchy", "hospital_transformer")
]
OUT = RAM / "scores/city"
NETS = RAM / "city_timexer"


def temperature(source):
    """[run, site, six-hourly step], the layout of the comparison."""
    from weather_inputs import issued

    T, _ = issued()
    plain = np.load(RAM / "paths/issued_6h.npy", mmap_mode="r")[:, :, ::12]
    np.testing.assert_allclose(plain, T, atol=1e-4)
    return (
        T
        if source == "issued"
        else np.array(np.load(RAM / "paths/issued_city.npy", mmap_mode="r")[:, :, ::12])
    )


def trees(model, inputs, source, draw=0):
    import models
    from grid import P
    from models import Fit, dataset

    if draw:  # another random training and validation sample, the same for both temperatures
        sample = models.sample
        models.sample = lambda a, first, last, n, seed: sample(
            a, first, last, n, seed + 1000 * draw
        )

    a = dataset(long=True)
    T = temperature(source)
    if source == "issued":
        np.testing.assert_allclose(a["w"]["temp"], T, atol=1e-3)
    a["w"], a["ifs"] = dict(a["w"], temp=T), dict(a["ifs"], temp=T)
    if model == "lightgbm":
        from fitted_nodes import rich_design

        rich_design()
        fit = Fit(a, {"temperature": "control", "rich": "rich"}[inputs], deadline=None)
    elif inputs == "rich":
        from rich_regression import RichRegression

        fit = RichRegression(a)
    else:
        from temperature_regression import Regression

        fit = Regression(a)
    return a, P, lambda b: fit.forecast(b, [0])[0][:, :HOURS]


def timexer(inputs, source, draw=0, trial=False):
    """Three seeds as in the comparison; draw 1 takes the next three seeds. Mean of the three networks."""
    import fit
    import frozen
    import torch
    from grid import P

    device = os.environ.get("TIMEXER_DEVICE", "cpu")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    torch.set_float32_matmul_precision("high")
    if inputs == "rich":
        from fitted_nodes import panel as rich_panel

        p, _ = rich_panel(False, device)
    else:
        from data import Panel

        p = Panel(device)
    T = temperature(source)
    past = frozen.values(
        dict(p.a, cov=dict(temp=T)), "temp", np.arange(len(p.a["hist"])), p.a["runs"]
    )
    new = [
        torch.as_tensor((np.nan_to_num(v, nan=10) - 10) / 6, device=device).float()
        for v in (past, T)
    ]
    if source == "issued":
        torch.testing.assert_close(new[0], p.past["temp"], atol=1e-3, rtol=0)
        torch.testing.assert_close(new[1], p.wx["temp"], atol=1e-3, rtol=0)
    else:
        assert (new[1] - p.wx["temp"]).abs().max() > 0.01
    p.past["temp"], p.wx["temp"] = new
    if device == "cpu":  # without the half precision of the GPU, which is slow here

        def predict(net, panel, inputs, lookback, u, j):
            return net(panel.window(u, j, lookback), panel.external(u, j, lookback, inputs))

        fit.predict = predict
    c = fit.chosen()
    folder = NETS / device / ("trial" if trial else source)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    nets = []
    for seed in fit.SEEDS[: 1 if trial else 3]:
        s = dict(c, seed=seed + 3 * draw)
        fit.train(
            p,
            inputs,
            dict(s, steps=2, batch=8) if trial else s,
            folder,
            rounds=1 if trial else fit.ROUNDS,
        )
        net = fit.build(inputs, c, len(p.levels))
        net.load_state_dict(torch.load(folder / f"{fit.label(inputs, s)}.pt", weights_only=True))
        nets.append(net.to(device).eval())

    @torch.no_grad()
    def forecast(b):
        u, j = torch.full((77,), b, device=device), torch.arange(77, device=device)
        q = [
            fit.predict(n, p, inputs, c["weeks"] * 336, u, j).sort(-1).values.clamp(min=0)
            for n in nets
        ]
        return torch.stack(q).mean(0).float().cpu().numpy()

    return p.a, P, forecast


def write(name, a, levels, forecast):
    tic, crps = time.time(), np.full((len(a["anchors"]), 77, HOURS), np.nan, "f4")
    for i, b in enumerate(a["anchors"]):
        crps[i] = (
            100
            * summary(a, b, np.asarray(forecast(int(b)), float), np.asarray(levels, float), True)[
                "crps"
            ]
        )
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez(OUT / f"{name}.npz", crps=crps)
    print(name, "CRPS", np.nanmean(crps).round(3), round(time.time() - tic), "s", flush=True)


def compare():
    a = panel()
    n = len(a["anchors"])
    block = np.arange(n) // 14
    w = np.random.default_rng(3).exponential(size=(4000, block.max() + 1))
    x = np.load(RAM / "paths/era5_1h.npy", mmap_mode="r")
    T = np.empty((n, 77, 7), "f4")
    for i, b in enumerate(a["anchors"]):
        run = a["runs"][b]
        T[i] = (
            np.asarray(x[run][:, a["slotutc"][b] - 48 * run + np.arange(HOURS)])
            .reshape(77, 7, 48)
            .mean(-1)
        )
    high = np.nanpercentile(T.transpose(1, 0, 2).reshape(77, -1), 95, axis=1)[None, :, None]
    days = {"all days": np.ones(T.shape, bool), "hottest 5% of days": high < T}
    days |= {
        g: np.broadcast_to((a["service"] == k)[None, :, None], T.shape)
        for k, g in enumerate(GROUPS)
    }
    rows = []
    for model in ("regression", "lightgbm", "timexer"):
        for inputs in ("temperature", "rich"):
            f = [OUT / f"{model}_{inputs}_{s}.npz" for s in ("issued", "city")]
            if not all(p.exists() for p in f):
                continue
            old, new = (np.load(p)["crps"].reshape(n, 77, 7, 48) for p in f)
            stored = RAM / "runs" / f"{model}_{inputs}/issued"
            c = [np.load(stored / f"{b}.npz") for b in a["anchors"][::40]]
            if "crps" in c[0].files:
                d = np.stack([100 * z["crps"] for z in c]) - old[::40].reshape(-1, 77, HOURS)
                print(
                    model,
                    inputs,
                    "fit again against the stored forecasts: mean difference",
                    np.nanmean(d).round(4),
                    "largest",
                    np.nanmax(np.abs(d)).round(3),
                )
            for scope, keep in days.items():
                k = keep[..., None]
                rows.append(
                    (
                        model,
                        inputs,
                        scope,
                        difference(old, k, block, w[:1])[0],
                        *difference(new - old, k, block, w),
                    )
                )
    t = pd.DataFrame(rows, columns=["model", "inputs", "days", "crps", "change", "lo", "hi"])
    t.to_csv(HOME / "city_model_scores.csv", index=False)
    print(t.round(4).to_string(index=False))


def draws():
    """Is the change larger than the differences between fits (LightGBM: training samples, TimeXer: groups of three seeds)?"""
    n = len(panel()["anchors"])
    rows = []
    for model, inputs in itertools.product(("lightgbm", "timexer"), ("temperature", "rich")):
        for d in range(20):
            f = [
                OUT / (f"{model}_{inputs}_{s}" + f"_d{d}" * (d > 0) + ".npz")
                for s in ("issued", "city")
            ]
            if all(p.exists() for p in f):
                old, new = (
                    np.nanmean(np.load(p)["crps"].reshape(n, 77, -1), axis=(0, 2)).mean() for p in f
                )
                rows.append((model, inputs, d, old, new, new - old))
    t = pd.DataFrame(rows, columns=["model", "inputs", "sample", "issued", "city", "change"])
    t.to_csv(HOME / "city_model_draws.csv", index=False)
    print(t.round(4).to_string(index=False))
    g = t.groupby(["model", "inputs"]).change
    print(
        pd.DataFrame(
            dict(mean=g.mean(), standard_error=g.std() / np.sqrt(g.size()), samples=g.size())
        ).round(4)
    )
    print(
        "spread of the reference between samples:",
        t.groupby(["model", "inputs"]).issued.std().round(4).to_dict(),
    )


def main():
    os.umask(0o077)
    if sys.argv[1] in ("compare", "draws"):
        return globals()[sys.argv[1]]()
    model, inputs, source = sys.argv[2:5]
    draw = int(sys.argv[6]) if sys.argv[5:6] == ["--draw"] else 0
    name = f"{model}_{inputs}_{source}" + f"_d{draw}" * (draw > 0)
    if model == "timexer":
        return write(name, *timexer(inputs, source, draw))
    return write(name, *trees(model, inputs, source, draw))


if __name__ == "__main__":
    main()
