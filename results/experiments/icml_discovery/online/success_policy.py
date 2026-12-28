"""One causal allocation network with four objectives supplied as input."""

import sys

from controls import HERE, B, P, equal, inputs, np, pd, performance
from policy import BASE_DIM, SEEDS, nn, prepare, torch
from success_controls import GUARD, TARGETS, hit

MODES = (0, *TARGETS)
CHECKPOINTS = (8, 16, 24)


def score(n):
    return nn.Sequential(
        nn.Linear(n, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def schedule(base, current, cap):
    future = torch.flip(torch.cumsum(torch.flip(base[:, 1:].exp(), [1]), dim=1), [1])
    future = torch.cat((future, torch.zeros_like(base[:, :1])), dim=1)
    w = current.exp()
    fraction = w / (w + future)
    remain = torch.full_like(base[:, 0], B)
    draws = []
    for step in fraction.unbind(1):
        action = torch.minimum(step * remain, cap)
        remain = remain - action
        draws.append(action)
    return torch.stack(draws, dim=1)


class Family(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.base = score(BASE_DIM + 4)
        self.update = score(width + 4)

    def forward(self, x, prior, mode):
        which = (
            torch.nn.functional.one_hot(mode, 4).to(x.dtype)[:, None, :].expand(-1, x.shape[1], -1)
        )
        f = torch.cat((x[:, :, :BASE_DIM], which), dim=2)
        b = (self.base(f).squeeze(-1) + prior).clamp(-12.0, 10.0)
        c = (b + self.update(torch.cat((x, which), dim=2)).squeeze(-1)).clamp(-15.0, 12.0)
        cap = x.new_tensor([P] + [g / 100.0 + GUARD for g in TARGETS])[mode]
        return schedule(b, c, cap)


def limit(actions):
    a = actions.numpy().astype(float)
    # Round off float32 representation of exact policy caps with float64 arithmetic.
    left = np.full(len(a), B)
    for i in range(a.shape[1]):
        a[:, i] = np.clip(a[:, i], 0, np.minimum(P, left))
        left -= a[:, i]
    return a


def infer(net, batch, mode):
    x, prior = batch
    net.eval()
    with torch.inference_mode():
        choices = torch.full((len(x),), mode, dtype=torch.long)
        return limit(
            torch.cat(
                [
                    net(x[i : i + 1024], prior[i : i + 1024], choices[i : i + 1024])
                    for i in range(0, len(x), 1024)
                ]
            )
        )


def fit_family(data, y, w, seed, epochs, callback):
    torch.manual_seed(seed)
    net = Family(data[0].shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.002)
    y = torch.from_numpy(y.astype("float32"))
    weights = torch.from_numpy(w.astype("float32"))
    grid = y.new_tensor(MODES) / 100.0
    for epoch in range(1, epochs + 1):
        net.train()
        if epoch == 16:
            for group in opt.param_groups:
                group["lr"] = 0.0015
        for ii in torch.randperm(len(y)).split(1024):
            mode = torch.randint(4, (len(ii),))
            opt.zero_grad(set_to_none=True)
            dispatch = net(data[0][ii], data[1][ii], mode)
            residual = (y[ii] - dispatch).clamp(min=0.0)
            # Smooth maximum for the conditional objectives, exact realised
            # maxima for validation and all reported test scores.
            d = 0.001
            gain = y[ii].amax(1) - d * torch.logsumexp(residual / d, dim=1)
            tau = 0.012 if epoch <= 5 else (0.005 if epoch <= 15 else 0.002)
            soft = torch.sigmoid((gain - grid[mode]) / tau)
            value = torch.where(mode == 0, gain / 0.2, soft)
            loss = -(value * weights[ii]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch in CHECKPOINTS:
            callback(net, epoch)
    return net


def validate(domain):
    train, val, _, _ = inputs(domain)
    mv, pv, yv = val()
    a, labels, w, b, mu, sd = prepare(train(), (mv, pv, yv))
    rows = []

    def record(net, epoch):
        row = {"epochs": epoch, "cases": len(yv)}
        for j, g in enumerate(MODES):
            v = performance(yv, infer(net, b, j))
            row["success_" + str(g) if g else "mean"] = equal(mv, hit(v, g) if g else v)
        row["criterion"] = np.mean([row["success_" + str(g)] for g in TARGETS])
        print(domain, row, flush=True)
        rows.append(row)

    fit_family(a, labels, w, SEEDS[0], max(CHECKPOINTS), record)
    table = pd.DataFrame(rows)
    table["chosen"] = False
    table.loc[table.criterion.idxmax(), "chosen"] = True
    table.to_csv(HERE / f"success_policy_validation_{domain}.csv", mode="x", index=False)


if __name__ == "__main__":
    validate(sys.argv[1])
