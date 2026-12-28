"""Fit only earlier panels. Validation by day, refit on all eligible training days."""

import time, sys, os
from pathlib import Path
import numpy as np
from common import *
import torch
from torch import nn
import multiprocessing as mp

SEEDS = (103, 413, 1709)
MODELS = ("levels", "residual", "transport")
CHECKS = (3, 8, 16)


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def inputs(f, mode):
    if mode == "levels":
        return f["raw"]
    return f["x"]


class Model(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, len(TAU) + 3),
        )

    def forward(self, x, a, s):
        u = self.net(x)
        if self.mode == "transport":
            center = (a * u[:, -3:].softmax(1)).sum(1, keepdim=True)
        elif self.mode == "residual":
            center = a[:, 0:1]
        else:
            return u[:, :-3]
        return center + s * u[:, :-3]


def arrays(data, mode):
    def tensor(z):
        return torch.from_numpy(z.reshape(-1, z.shape[-1]).astype("float32"))

    return (tensor(inputs(data, mode)), tensor(data["anchor"]), tensor(data["scale"]))


def forward(model, x, a, s, mu, sd):
    model.eval()
    with torch.inference_mode():
        q = torch.cat(
            [
                model(((x[k : k + 8192] - mu) / sd).clamp(-8, 8), a[k : k + 8192], s[k : k + 8192])
                for k in range(0, len(x), 8192)
            ]
        ).numpy()
    return np.maximum(np.sort(q, axis=1), 0).reshape(-1, NT, len(TAU))


def load_predict(ck, data):
    model = Model(len(ck["mu"]), ck["mode"])
    model.load_state_dict(ck["net"])
    return forward(model, *arrays(data, ck["mode"]), ck["mu"], ck["sd"])


def train(job):
    mode, seed, ep = job
    x, a, s = arrays(f, mode)
    y = torch.from_numpy(f["target"].ravel().astype("float32"))[:, None]
    torch.manual_seed(seed)
    t0 = time.time()
    ix = index(tr if ep is None else elig)
    xt, at, st, yt = [v[ix] for v in (x, a, s, y)]
    wt = torch.as_tensor(
        np.repeat(weights(meta.iloc[tr if ep is None else elig]), NT), dtype=torch.float32
    )
    # Fit the same score on mean-normalised levels, capped influence of very large scales on gradients.
    mu = xt.mean(0)
    sd = xt.std(0).clamp(min=0.02)
    xt = ((xt - mu) / sd).clamp(-8, 8)
    net = Model(x.shape[1], mode)
    # All methods train in the same units. Only residual coordinates differ.
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CHECKS[-1], eta_min=0.0004)
    batch = min(2048, max(96, len(xt) // 50))
    tau = torch.tensor(TAU, dtype=torch.float32)[None, :]
    rows = []
    for epoch in range(1, (ep or CHECKS[-1]) + 1):
        net.train()
        for ii in torch.randperm(len(xt)).split(batch):
            pred = net(xt[ii], at[ii], st[ii])
            e = yt[ii] - pred
            obj = (torch.maximum(e * tau, e * (tau - 1)).mean(1) * wt[ii]).mean()
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sch.step()
        if ep is None and epoch in CHECKS:
            iv = index(va)
            pr = forward(net, x[iv], a[iv], s[iv], mu, sd)
            loss = (score(pr, f["target"][va])["crps"] * weights(meta.iloc[va])).mean()
            rows.append(dict(task=task, model=mode, seed=seed, epoch=epoch, crps=loss))
    state = dict(
        net=net.state_dict(), mu=mu, sd=sd, mode=mode, seed=seed, n=len(ix) // NT, epochs=ep
    )
    print(task, mode, seed, ep or "validation", round(time.time() - t0, 1), flush=True)
    if ep is None:
        return rows
    # Keep weights local to the job until evaluation. No forecasts, identifiers or weights in report.
    torch.save(state, cache / f"{task}_{mode}_{seed}.pt")


if __name__ == "__main__":
    configure()
    task = sys.argv[1]
    cache = Path(os.environ["RUN_CACHE"])
    cache.mkdir(exist_ok=True, parents=True)
    meta, tr, va, elig = trainidx(task)
    _, f = dataset(task, "train")
    print(task, len(tr), len(va), len(elig), flush=True)
    with mp.get_context("fork").Pool(int(sys.argv[2])) as pool:
        v = pd.DataFrame(sum(pool.map(train, [(m, s, None) for s in SEEDS for m in MODELS]), []))
        v.to_csv(ROOT / "fits" / f"{task}_validation.csv", index=False)
        best = (
            v.groupby(["model", "epoch"])
            .crps.mean()
            .reset_index()
            .sort_values(["crps", "epoch"])
            .drop_duplicates("model")
        )
        best["task"] = task
        best["training"] = len(tr)
        best["validation"] = len(va)
        best["eligible"] = len(elig)
        best.to_csv(ROOT / "fits" / f"{task}_choice.csv", index=False)
        print(best.to_string(index=False), flush=True)
        pool.map(train, [(r.model, s, r.epoch) for s in SEEDS for r in best.itertuples()])
    print("Finished", task, flush=True)
