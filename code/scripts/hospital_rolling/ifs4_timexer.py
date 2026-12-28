"""Refit TimeXer with the four EMOS/ECC member channels, using original tuning and seeds."""

import os, sys, time, shutil
import torch
import numpy as np
from ensemble_source import ROOT
from ifs4_native import WX4, OUTPUT, make, prepare, RUN_OFFSETS
from ensemble_score import store
from grid import P

sys.path.insert(0, str(ROOT / "code/scripts/hospital_transformer"))
from data import Panel, HOURS
from fit import SEEDS, chosen, build, train, label
from evaluate import forecast


class Local(Panel):
    def __init__(self, style):
        super().__init__()
        a = make("solar", style)
        # Discard inherited control/mean predictors. Retain the original calendar only.
        self.a = a
        self.wx = {}
        self.past = {}
        self.groups = {}
        for name, (k, v) in a["channels"].items():
            if k == "holiday":
                continue
            shift, scale = (10, 6) if k == "temp" else (0, 200)
            self.groups[name] = k
            self.wx[name] = torch.as_tensor((v - shift) / scale, device=self.device)
            self.past[name] = torch.as_tensor((a["past"][name] - shift) / scale, device=self.device)

    def external(self, u, j, lookback, inputs):
        t = u[:, None] + torch.arange(-lookback, HOURS, device=u.device)
        run = self.runs[u][:, None]
        step = self.utc[t[:, lookback:]] - 48 * run
        left, right = step // 12, (step + 11) // 12
        out = [self.cal[:, t].transpose(0, 1)]
        for name, k in self.groups.items():
            if k == "sun_mean" and inputs == "temperature":
                continue
            x = self.wx[name][run, j[:, None], right]
            if k == "temp":
                c = self.wx[name][run, j[:, None], left]
                x = c + (x - c) * (step % 12) / 12
            out.append(torch.cat([self.past[name][t[:, :lookback], j[:, None]], x], 1)[:, None])
        return torch.cat(out, 1)


def run(style, deadline):
    assert os.getenv("SENSE_TIMEXER_LANE") == "1" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    panel = Local(style)
    a = panel.a
    folder = WX4 / "timexer" / style
    folder.mkdir(exist_ok=True, parents=True)
    c = chosen()
    lookback = c["weeks"] * 336
    models = {}
    for key in ["temperature", "solar"]:
        nets = []
        for u in [int(a["split"][0]), int(a["anchors"][0]), int(a["anchors"][-1] + 36)]:
            x, z = prepare(a, "solar", u)
            ext = (
                panel.external(
                    torch.full((77,), u, device="cuda"),
                    torch.arange(77, device="cuda"),
                    lookback,
                    key,
                )
                .cpu()
                .numpy()
            )
            assert np.isfinite(ext).all()
            j = 7
            for i, (name, (k, v)) in enumerate(a["channels"].items(), 1):
                if k == "holiday" or (key == "temperature" and k == "sun_mean"):
                    continue
                shift, scale = (10, 6) if k == "temp" else (0, 200)
                np.testing.assert_allclose(
                    ext[:, j] * scale + shift,
                    np.c_[x[:, i, -lookback:], z[:, i, :HOURS]],
                    atol=0.0002,
                )
                j += 1
            assert j == ext.shape[1]
        print("matched Chronos inputs", key, ext.shape, flush=True)
        for seed in SEEDS:
            cfg = dict(c, seed=seed)
            if time.time() > deadline - 300:
                return
            train(panel, key, cfg, folder)
            net = build(key, cfg, len(P))
            net.load_state_dict(torch.load(folder / (label(key, cfg) + ".pt"), weights_only=True))
            nets.append(net.to(panel.device).eval())
        models[key] = nets
    for off in RUN_OFFSETS:
        for key, nets in models.items():
            for b in a["anchors"]:
                if time.time() > deadline - 10:
                    return
                path = OUTPUT / style / ("timexer_" + key) / str(off) / str(b)
                if (path / "scores.npz").exists():
                    continue
                if shutil.disk_usage(WX4).free < 36 * 2**30:
                    raise OSError("disk reserve")
                q = forecast(nets, int(b + off), panel=panel, inputs=key, lookback=lookback)
                assert np.isfinite(q).all() and q.shape == (77, 336, len(P))
                path.mkdir(exist_ok=True, parents=True)
                store(
                    path,
                    "timexer_" + key,
                    a,
                    int(b),
                    off,
                    (q * a["scale"][:, None, None]).astype("f"),
                    P,
                )


if __name__ == "__main__":
    os.umask(0o077)
    run(sys.argv[1], int(sys.argv[2]))
