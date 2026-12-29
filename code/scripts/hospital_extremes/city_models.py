# ruff: noqa: PD011 (torch sort, not pandas)
"""Trained models fitted again with the issued temperature corrected towards the 2 km model at each site (city heat), against the
same fit with the issued temperature. Rule C of the protocol (28 December 2026, 22:50 UTC). Periods, settings, samples and seeds are those of the comparison.

    python city_models.py fit lightgbm|regression|timexer temperature|rich issued|city [--seed I]     one fit; TimeXer: first each seed (0 to 2), then without --seed the forecasts
    python city_models.py compare     writes city_model_scores.csv
    python city_models.py draws       LightGBM with other training samples (fit ... --draw K): writes city_model_draws.csv

"rich" has the four other weather variables unchanged. The correction was learned on the estimation period only (temperature_paths.py).
TimeXer runs on the CPU in single precision here, so its reference is fitted again in the same way.
"""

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


def timexer(inputs, source, seeds=None, trial=False):
    """Three seeds. With seeds, only these are fitted and nothing is returned."""
    import fit
    import frozen
    import torch
    from grid import P

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    if inputs == "rich":
        from fitted_nodes import panel as rich_panel

        p, _ = rich_panel(False, "cpu")
    else:
        from data import Panel

        p = Panel("cpu")
    T = temperature(source)
    past = frozen.values(
        dict(p.a, cov=dict(temp=T)), "temp", np.arange(len(p.a["hist"])), p.a["runs"]
    )
    new = [torch.as_tensor((np.nan_to_num(v, nan=10) - 10) / 6).float() for v in (past, T)]
    if source == "issued":
        torch.testing.assert_close(new[0], p.past["temp"], atol=1e-3, rtol=0)
        torch.testing.assert_close(new[1], p.wx["temp"], atol=1e-3, rtol=0)
    p.past["temp"], p.wx["temp"] = new

    def predict(
        net, panel, inputs, lookback, u, j
    ):  # as fit.predict, without the half precision of the GPU
        return net(panel.window(u, j, lookback), panel.external(u, j, lookback, inputs))

    fit.predict = predict
    c = fit.chosen()
    folder = NETS / ("trial" if trial else source)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if seeds is not None:
        for seed in seeds:
            fit.train(
                p,
                inputs,
                dict(c, seed=seed, **(dict(steps=2, batch=8) if trial else {})),
                folder,
                rounds=1 if trial else fit.ROUNDS,
            )
        return None
    nets = []
    for seed in fit.SEEDS:
        net = fit.build(inputs, c, len(p.levels))
        net.load_state_dict(
            torch.load(folder / f"{fit.label(inputs, dict(c, seed=seed))}.pt", weights_only=True)
        )
        nets.append(net.eval())

    @torch.no_grad()
    def forecast(b):
        u, j = torch.full((77,), b), torch.arange(77)
        q = [
            predict(n, p, inputs, c["weeks"] * 336, u, j).sort(-1).values.clamp(min=0) for n in nets
        ]
        return torch.stack(q).mean(0).float().numpy()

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
    """Is the change of LightGBM larger than the differences between training samples?"""
    n = len(panel()["anchors"])
    rows = []
    for inputs in ("temperature", "rich"):
        for d in range(20):
            f = [
                OUT / (f"lightgbm_{inputs}_{s}" + f"_d{d}" * (d > 0) + ".npz")
                for s in ("issued", "city")
            ]
            if all(p.exists() for p in f):
                old, new = (
                    np.nanmean(np.load(p)["crps"].reshape(n, 77, -1), axis=(0, 2)).mean() for p in f
                )
                rows.append((inputs, d, old, new, new - old))
    t = pd.DataFrame(rows, columns=["inputs", "sample", "issued", "city", "change"])
    t.to_csv(HOME / "city_model_draws.csv", index=False)
    print(t.round(4).to_string(index=False))
    g = t.groupby("inputs").change
    print(
        pd.DataFrame(
            dict(mean=g.mean(), standard_error=g.std() / np.sqrt(g.size()), samples=g.size())
        ).round(4)
    )
    print(
        "spread of the reference between samples:",
        t.groupby("inputs").issued.std().round(4).to_dict(),
    )


def main():
    os.umask(0o077)
    if sys.argv[1] in ("compare", "draws"):
        return globals()[sys.argv[1]]()
    model, inputs, source = sys.argv[2:5]
    if model == "timexer":
        from fit import SEEDS

        if sys.argv[5:6] == ["--seed"]:
            return timexer(inputs, source, [SEEDS[int(sys.argv[6])]])
        if sys.argv[5:6] == ["--check"]:
            return timexer(inputs, source, SEEDS[:1], trial=True)
        return write(f"timexer_{inputs}_{source}", *timexer(inputs, source))
    draw = int(sys.argv[6]) if sys.argv[5:6] == ["--draw"] else 0
    return write(
        f"{model}_{inputs}_{source}" + f"_d{draw}" * (draw > 0), *trees(model, inputs, source, draw)
    )


if __name__ == "__main__":
    main()
