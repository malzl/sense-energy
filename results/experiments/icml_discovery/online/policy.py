"""Optimise peak reduction by sharing the remaining budget over future slots.

The denominator for future slots contains only day-ahead forecast scores.
Only the numerator (and its own normalisation) can use lagged observations.
Complete realised profiles enter the loss, never the contemporaneous decision.
"""

import sys
import time

from controls import HERE, B, P, equal, inputs, np, pd, performance
from learn import features

# isort: split
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEEDS = (413, 103, 1709)
EPOCHS = (3, 8, 16)
BASE_DIM = 18


class Allocation(nn.Module):
    def __init__(self, width, conditional):
        super().__init__()

        def score(dim):
            return nn.Sequential(
                nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
            )

        self.base = score(BASE_DIM)
        self.update = score(width) if conditional else None

    def forward(self, x, prior):
        base = (self.base(x[:, :, :BASE_DIM]).squeeze(-1) + prior).clamp(-12.0, 10.0)
        current = base
        if self.update is not None:
            current = (base + self.update(x).squeeze(-1)).clamp(-15.0, 12.0)
        # Later priorities are known at issue time. Lagged features never
        # enter another slot in this computation.
        future = torch.flip(torch.cumsum(torch.flip(base[:, 1:].exp(), [1]), dim=1), [1])
        future = torch.cat((future, torch.zeros_like(base[:, :1])), dim=1)
        w = current.exp()
        fraction = w / (w + future)
        remain = torch.full_like(base[:, 0], B)
        draws = []
        for step in fraction.unbind(1):
            action = (step * remain).clamp(0.0, P)
            remain = remain - action
            draws.append(action)
        return torch.stack(draws, dim=1)


def tensor(x, mean, sd):
    prior = torch.from_numpy(np.clip(x[:, :, 5] / 0.08, -7.0, 0.0))
    z = torch.from_numpy(x)
    return ((z - mean) / sd).clamp(-6.0, 6.0), prior


def predict(net, batch):
    net.eval()
    with torch.inference_mode():
        z, prior = batch
        fractions = (
            torch.cat([net(z[i : i + 1024], prior[i : i + 1024]) for i in range(0, len(z), 1024)])
            .numpy()
            .astype(float)
        )
    # Enforce physical constraints at float64 precision after the float32 fit.
    remaining = np.full(len(z), B)
    for i in range(fractions.shape[1]):
        fractions[:, i] = np.clip(fractions[:, i], 0, np.minimum(P, remaining))
        remaining -= fractions[:, i]
    return fractions


def fit(x, y, w, batch, condition, seed, epochs):
    torch.manual_seed(seed)
    net = Allocation(x[0].shape[-1], condition)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.002)
    y = torch.from_numpy(y.astype("float32"))
    w = torch.from_numpy(w.astype("float32"))
    out = {}
    for epoch in range(1, max(epochs) + 1):
        net.train()
        if epoch == 10:
            for g in opt.param_groups:
                g["lr"] = 0.0015
        for ii in torch.randperm(len(y)).split(1024):
            opt.zero_grad(set_to_none=True)
            dispatch = net(x[0][ii], x[1][ii])
            residual = (y[ii] - dispatch).clamp(min=0.0)
            # Smooth maximum only during optimisation. Evaluate the exact peak.
            temp = 0.025 if epoch <= 3 else 0.01
            loss = (temp * torch.logsumexp(residual / temp, dim=1) * w[ii]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch in epochs:
            out[epoch] = predict(net, batch)
    return out, net


def prepare(train, other, lag=1):
    m, p, y = train
    target, q, z = other
    x = features(m, p, y, True, lag)
    xv = features(target, q, z, True, lag)
    mean = torch.from_numpy(x.mean(axis=(0, 1)))
    sd = torch.from_numpy(x.std(axis=(0, 1))).clamp(min=0.03)
    a = tensor(x, mean, sd)
    b = tensor(xv, mean, sd)
    weights = 1.0 / m.groupby("j").j.transform("size").to_numpy()
    return a, y, weights / weights.mean(), b, mean, sd


def causality_check(model, mean, sd, other, lag=1):
    m, p, y = other
    m, p, y = m.iloc[:48], p[:48], y[:48]
    changed = y.copy()
    # Row t has all readings unavailable before its command replaced.
    altered = np.triu(np.ones((48, 48), bool), k=1 - lag)
    changed[altered] = 1000.0
    a, b = [predict(model, tensor(features(m, p, v, True, lag), mean, sd)) for v in (y, changed)]
    np.testing.assert_array_equal(a[np.tril_indices(48)], b[np.tril_indices(48)])


def validate(domain):
    start = time.monotonic()
    train, val, _, _ = inputs(domain)
    other = val()
    a, y, w, b, mu, sd = prepare(train(), other)
    rows = []
    for condition in (True, False):
        results, model = fit(a, y, w, b, condition, SEEDS[0], EPOCHS)
        causality_check(model, mu, sd, other)
        for epoch, actions in results.items():
            reward = performance(other[-1], actions)
            row = dict(
                condition=condition, epochs=epoch, mean=equal(other[0], reward), cases=len(other[0])
            )
            print(domain, row, round(time.monotonic() - start, 1), flush=True)
            rows.append(row)
    table = pd.DataFrame(rows)
    table["chosen"] = False
    table.loc[table.groupby("condition")["mean"].idxmax(), "chosen"] = True
    table.to_csv(HERE / f"policy_validation_{domain}.csv", mode="x", index=False)


if __name__ == "__main__":
    validate(sys.argv[1])
