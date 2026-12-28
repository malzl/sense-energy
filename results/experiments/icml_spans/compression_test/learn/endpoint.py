"""Smaller predictive distribution with endpoint and duration parameters.
The additive model restricts the span law. The empirical compression theorem
does not say that this parametric family can represent all expected reductions.
"""

import compare as c
import numpy as np
import pandas as pd
import torch
from torch import nn
from compare import B, H, T, task, OUT, SEEDS, load, sel


class Endpoints(nn.Module):
    def __init__(self, width, channels):
        super().__init__()
        base = sel.encoder("separate", width, channels)
        self.encoder = base.encoder
        self.mix = base.mix
        self.points = nn.Conv1d(width, 2 * B, 1)
        self.duration = nn.Linear(width, B * (H + 1))
        self.register_buffer("ends", torch.arange(H)[:, None] + torch.arange(T)[None, :])

    def forward(self, x):
        z = self.encoder(x)
        s = z.amax(2)
        h = self.mix(torch.cat([z, s[:, :, None].expand_as(z)], dim=1))
        start, finish = self.points(h).chunk(2, dim=1)
        d = self.duration(s).reshape(-1, B, H + 1)
        u = start[:, :, None, :] + finish[:, :, self.ends.clamp(max=T - 1)] + d[:, :, :H, None]
        logits = u.masked_fill(self.ends[None, None] >= T, -1000.0).flatten(2)
        return torch.cat([logits, d[:, :, -1:] + 5], dim=2).log_softmax(-1)


def encoder(loss, width, channels):
    assert loss == "separate"
    return Endpoints(width, channels)


if __name__ == "__main__":
    sel.configure()
    c.encoder = encoder
    jobs = [("compact", "separate", s) for s in SEEDS]
    meta, tr, va = c.split(task)
    c.choice = {}
    for mode in ("select", "refit"):
        idx = tr if mode == "select" else c.fit_indices(task, meta)
        _, c.xt, _, _, _ = c.make("train", idx)
        c.labels_by_loss = {
            "separate": c.build_targets(load(task, "train", "label")[idx], "separate")
        }
        if mode == "select":
            c.me, c.xe, c.he, c.te, _ = c.make("train", va)
            val = pd.DataFrame(sum(c.run(jobs), [])).sort_values(["epoch", "weight", "seed"])
            val.to_csv(OUT / "endpoint_validation.csv", index=False)
            mean = val.groupby(["epoch", "weight"], as_index=False).use.mean()
            chosen = mean.sort_values(
                ["use", "weight", "epoch"], ascending=[False, True, True]
            ).iloc[0]
            c.choice = {("compact", "separate"): chosen}
            chosen.to_frame().T.to_csv(OUT / "endpoint_selected.csv", index=False)
            print(task, chosen, flush=True)
        else:
            c.me, c.xe, c.he, c.te, y = c.make("test", np.arange(len(load(task, "test", "y"))))
            c.realised = c.budget.reductions(y)
            trial = sorted(c.run(jobs), key=lambda r: r[2])
            results = {
                "history": c.assess(c.he),
                "endpoint": c.average([r[3] for r in trial]),
                "endpoint_alone": c.average([r[4] for r in trial]),
            }
            orig = pd.read_csv(c.S / "review_rerun/tables" / ("validation_choice_" + task + ".csv"))
            xfull = load(task, "test", "x")
            for rule in orig.itertuples():
                if rule.method == "alternative":
                    results[rule.method] = c.assess(
                        c.mix(c.he, c.values(load(task, "test", "alt")), rule.weight)
                    )
                    continue
                prev = []
                for seed in SEEDS:
                    v, _ = c.restore(task, rule, seed, xfull)
                    prev.append(c.assess(c.mix(c.he, v, rule.weight)))
                results[rule.method] = c.average(prev)
            df = c.comparisons(task, c.me, results, 14)
            df.to_csv(OUT / "endpoint_test.csv", index=False)
            print(
                df.query("method=='endpoint' and metric=='nine'")[
                    ["ref", "mean", "diff", "low", "high"]
                ].to_string(index=False),
                flush=True,
            )
    print("finished", task, flush=True)
