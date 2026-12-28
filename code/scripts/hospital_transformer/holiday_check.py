"""How much does each TimeXer network use the bank holiday flag?

Scores the first 24 hours on the weekday bank holidays of the test with the flag as issued and with
the flag set to zero, for every network and for the average of three. One pass.
"""

import json
import sys

import numpy as np
import torch
from data import HOME, Panel
from evaluate import networks
from fit import predict

torch.set_num_threads(1)
torch.set_grad_enabled(False)
panel = Panel("cuda")
a, P = panel.a, panel.levels.cpu().numpy()
u0 = a["anchors"]
t = u0[:, None] + np.arange(48)
hit = (a["holiday"][t] == 1) & (a["weekday"][t] < 5)
issues = u0[hit.any(1)]
sites = torch.arange(77, device=panel.device)
kept = panel.cal.clone()
off = kept.clone()
off[0] = 0
half = np.diff(np.r_[0, (P[1:] + P[:-1]) / 2, 1])


def crps(q, y):
    loss = 2 * ((y[..., None] <= q) - P) * (q - y[..., None])
    return (loss * half).sum(-1)


out = {}
for inputs in sys.argv[1:]:
    nets, lookback = networks(inputs, panel)
    for flag, cal in (("on", kept), ("off", off)):
        panel.cal = cal
        rows, moved = [], []
        for b in issues:
            u = torch.full((77,), int(b), device=panel.device)
            q = [
                predict(n, panel, inputs, lookback, u, sites)
                .float()
                .sort(-1)
                .values.clamp(min=0)[:, :48]
                for n in nets
            ]
            q = np.stack([x.cpu().numpy() for x in [*q, torch.stack(q).mean(0)]])
            y = panel.y[b : b + 48].T.cpu().numpy()
            m = (a["holiday"][b : b + 48] == 1) & (a["weekday"][b : b + 48] < 5)
            rows.append(100 * np.nanmean(crps(q, np.broadcast_to(y, (4, 77, 48)))[:, :, m], axis=2))
            moved.append(q[:, :, m][..., len(P) // 2].mean((1, 2)))
        s = np.nanmean(np.stack(rows), axis=(0, 2))
        out[f"{inputs}_{flag}"] = dict(
            crps=s.round(2).tolist(), median=np.mean(moved, 0).round(3).tolist()
        )
        print(
            inputs,
            "flag",
            flag,
            "CRPS per network, average:",
            s.round(2),
            "median level:",
            np.mean(moved, 0).round(3),
            flush=True,
        )
    panel.cal = kept
print("issues", len(issues))
(HOME / f"private/holiday_check_{'_'.join(sys.argv[1:])}.json").write_text(
    json.dumps(out, indent=1)
)
