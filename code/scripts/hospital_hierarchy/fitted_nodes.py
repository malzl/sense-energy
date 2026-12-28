"""LightGBM and TimeXer with other inputs or for the sums in the hierarchy. Same periods, settings and seeds as the
comparison; nothing is tuned again.

    python fitted_nodes.py lightgbm nodes INPUTS      sums of the hierarchy; one fit for all 92 series (CPU)
    python fitted_nodes.py lightgbm sites rich        77 sites, all weather variables (CPU)
    python fitted_nodes.py timexer nodes INPUTS       three networks for all 92 series (GPU)
    python fitted_nodes.py timexer sites rich         three networks for the 77 sites (GPU)
    python fitted_nodes.py MODEL sites INPUTS         the published models again, to have all quantiles at hand

INPUTS: calendar, temperature or rich. "rich" is the calendar with the forecasts of temperature, irradiance, humidity,
wind speed and precipitation, as the Chronos models receive them. Forecasts for the test issues (and for the validation
issues, to measure dependence) are written like those of forecast_nodes.py.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from nodes import HOURS, RAM, ROOT, expand, hierarchy, issues

sys.path.insert(0, str(ROOT / "code/scripts/hospital_transformer"))
WEATHER = {
    "temp": (10, 6),
    "sun_mean": (0, 200),
    "humidity_mean": (0.8, 0.15),
    "wind_mean": (4, 2),
    "rain_mean": (0, 2),
}
FOLDER = RAM / "timexer"


def write(folder, b, q, levels, nodes):
    tmp = folder / f"{b}.part.npz"
    np.savez(tmp, p=levels, q=q.astype("f2"), nodes=nodes)
    tmp.replace(folder / f"{b}.npz")


# ---------------------------------------------------------------- LightGBM


def rich_design():
    """Adds the arm "rich": the control arm (calendar and temperature) with the four other weather variables."""
    import features

    old = features.weather

    def weather(a, group, u, j, t):
        if group != "rich":
            return old(a, group, u, j, t)
        f = old(a, "control", u, j, t)
        step = a["utcslot"][t] - 48 * a["run"][u]
        right, left = (step + 11) // 12, step // 12
        for k in list(WEATHER)[1:]:
            z = a["ifs"][k]
            last = z.shape[-1] - 1
            x = z[a["run"][u], j, np.minimum(right, last)]
            if k in ("humidity_mean", "wind_mean"):
                c = z[a["run"][u], j, np.minimum(left, last)]
                x = c + (x - c) * (step % 12) / 12
            f[k] = np.where(right <= last, x, np.nan)
        return f

    features.weather = weather


def lightgbm_panel(nodes):
    from models import dataset

    a = dataset(long=True)
    if not nodes:
        return a, None
    h = hierarchy()
    b = expand(a, h)
    from verify import prepare

    n = len(h["S"])
    W = h["W"]
    for k in ("w", "ifs"):
        b[k] = {
            v: np.einsum("nj,rjs->rns", W, a[k][v]).astype("f")
            for v in ("temp", *list(WEATHER)[1:])
            if v in a[k]
        }
    import pandas as pd

    y, x = b["y"], b["hist"]
    b["recent"] = pd.DataFrame(y).ffill().fillna(0).to_numpy("f")
    b["week"] = pd.DataFrame(x).rolling(336).mean().shift(1).to_numpy("f").clip(min=0.01)
    b["lastday"] = pd.DataFrame(x).rolling(48).mean().shift(1).to_numpy("f")
    b["mean6"] = pd.DataFrame(x).rolling(12).mean().shift(1).to_numpy("f")
    e = (x - np.roll(x, 336, axis=0)) / np.roll(b["week"], -1, axis=0)
    b["innov"] = np.clip(pd.DataFrame(e).rolling(6).mean().shift(1).to_numpy("f"), -3, 3)
    b["adj"] = {}
    for k in ("trust", "service", "area", "chp"):
        b[k] = np.zeros(n, int)
    # The same steps for the 77 sites must give the panel of the comparison.
    j = h["twin"] >= 0
    for k in ("week", "lastday", "mean6", "innov", "recent"):
        np.testing.assert_allclose(b[k][400:, j], a[k][400:, h["twin"][j]], rtol=1e-4, atol=1e-3)
    np.testing.assert_array_equal(b["ok"][:, j], a["ok"][:, h["twin"][j]])
    assert prepare is not None
    return b, h


def lightgbm(what, inputs):
    from grid import P
    from models import Fit

    rich_design()
    a, h = lightgbm_panel(what == "nodes")
    tic = time.time()
    fit = Fit(
        a, {"calendar": "calendar", "temperature": "control", "rich": "rich"}[inputs], deadline=None
    )
    folder = RAM / what / f"lightgbm_{inputs}"
    folder.mkdir(parents=True, exist_ok=True)
    val, end = a["split"][2:4]
    everything = np.arange(len(a["scale"]))
    for i, b in enumerate(np.r_[a["anchors"], issues(a, val, end)]):
        if not (folder / f"{b}.npz").exists():
            write(folder, b, fit.forecast(int(b), [0])[0][:, :HOURS], P, everything)
        if i % 100 == 0:
            print("lightgbm", what, inputs, i, round(time.time() - tic), "s", flush=True)


# ---------------------------------------------------------------- TimeXer


def panel(nodes, device):
    """The benchmark panel with more weather variables and, if asked, with the series of the hierarchy."""
    import data
    import torch

    data.SETS["rich"] = 7 + len(WEATHER)
    p = data.Panel(device)
    import frozen

    frozen.SPECS["full5"] = ("large", 32768, "rich", "local")
    a = frozen.setup("full5")
    h = hierarchy(a) if nodes else None
    if nodes:
        a = expand(a, h)
    put = lambda x: torch.as_tensor(np.asarray(x, "f4"), device=device)  # noqa: E731
    p.a = dict(p.a, **{k: a[k] for k in ("y", "hist", "scale", "ok", "past", "cov")})
    p.scale, p.hist, p.y = put(a["scale"]), put(a["hist"] / a["scale"]), put(a["y"] / a["scale"])
    p.past = {k: put((np.nan_to_num(a["past"][k], nan=m) - m) / s) for k, (m, s) in WEATHER.items()}
    p.wx = {k: put((a["cov"][k] - m) / s) for k, (m, s) in WEATHER.items()}

    def external(u, j, lookback, inputs):
        count = data.SETS[inputs]
        if not count:
            return None
        t = u[:, None] + torch.arange(-lookback, HOURS, device=u.device)
        out = [p.cal[:, t].transpose(0, 1)]
        for k in list(WEATHER)[: count - 7]:
            run = p.runs[u][:, None]
            step = p.utc[t[:, lookback:]] - 48 * run
            x = p.wx[k][run, j[:, None], (step + 11) // 12]
            if k not in ("sun_mean", "rain_mean"):
                c = p.wx[k][run, j[:, None], step // 12]
                x = c + (x - c) * (step % 12) / 12
            out.append(torch.cat([p.past[k][t[:, :lookback], j[:, None]], x], dim=1)[:, None])
        return torch.cat(out, dim=1)

    if (
        not nodes
    ):  # the new code must return exactly the published inputs for temperature and irradiance
        u, j = (
            torch.full((77,), int(a["anchors"][20]), device=device),
            torch.arange(77, device=device),
        )
        torch.testing.assert_close(external(u, j, 672, "solar"), p.external(u, j, 672, "solar"))
    p.external = external
    return p, h


def networks(p, what, inputs, train=True):
    import fit
    import torch

    n = len(p.scale)

    @torch.no_grad()
    def validate(net, panel, inputs, lookback, cases, stop):
        net.eval()
        total = torch.zeros(n, 2, dtype=torch.float64, device=panel.device)
        for u, j in zip(cases[0].split(1024), cases[1].split(1024), strict=True):
            q = fit.predict(net, panel, inputs, lookback, u, j).sort(-1).values.clamp(min=0)  # noqa: PD011
            loss, ok = fit.pinball(q, panel.target(u, j, stop), panel)
            total.index_add_(0, j, torch.stack([ok.sum(1), (loss * ok).sum(1)], 1).double())
        return 100 * (total[:, 1] / total[:, 0]).nanmean().item()

    fit.validate = validate
    folder = FOLDER / what
    folder.mkdir(parents=True, exist_ok=True)
    c, nets = fit.chosen(), []
    for seed in fit.SEEDS:
        if train:
            fit.train(p, inputs, dict(c, seed=seed), folder)
        net = fit.build(inputs, c, len(p.levels))
        net.load_state_dict(
            torch.load(folder / f"{fit.label(inputs, dict(c, seed=seed))}.pt", weights_only=True)
        )
        nets.append(net.to(p.device).eval())
    return nets, c["weeks"] * 336


def timexer(what, inputs):
    import fit
    import torch
    from grid import P

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    p, _ = panel(what == "nodes", "cuda")
    if what == "sites" and inputs != "rich":  # the published networks of the comparison
        import evaluate

        nets, lookback = evaluate.networks(inputs, p)
    else:
        nets, lookback = networks(p, what, inputs)
    n, folder = len(p.scale), RAM / what / f"timexer_{inputs}"
    folder.mkdir(parents=True, exist_ok=True)
    val, end = p.a["split"][2:4]
    with torch.no_grad():
        for b in np.r_[p.a["anchors"], issues(p.a, val, end)]:
            u, j = torch.full((n,), int(b), device=p.device), torch.arange(n, device=p.device)
            q = [
                fit.predict(net, p, inputs, lookback, u, j).sort(-1).values.clamp(min=0)  # noqa: PD011
                for net in nets
            ]  # noqa: PD011
            write(folder, b, torch.stack(q).mean(0).float().cpu().numpy(), P, np.arange(n))
    print("timexer", what, inputs, "written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["lightgbm", "timexer"])
    parser.add_argument("what", choices=["nodes", "sites"])
    parser.add_argument("inputs", choices=["calendar", "temperature", "rich"])
    args = parser.parse_args()
    os.umask(0o077)
    assert Path(RAM).parent.exists()
    dict(lightgbm=lightgbm, timexer=timexer)[args.model](args.what, args.inputs)
