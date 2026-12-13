"""Small temporal graph neural forecaster with self, geographic, correlated and shuffled edges."""

import numpy as np
import pandas as pd
import torch
from design import DATES, load
from scipy.interpolate import interp1d
from spatial import LEVELS, adjacency, geography
from torch import nn
from windows import save_predictions

Q = np.array([0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 0.95])


class Network(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(2, width, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(width * 4, width),
        )
        self.peer = nn.Linear(width, width, bias=False)
        self.decoder = nn.Sequential(
            nn.Linear(width * 2 + 12, 32), nn.SiLU(), nn.Linear(32, len(Q))
        )

    def forward(self, past, known, weights, available):
        b, n, t, c = past.shape
        own = self.temporal(past.reshape(b * n, t, c).transpose(1, 2)).reshape(b, n, -1)
        w = weights[None] * available[:, None, :]
        peers = (w @ own) / w.sum(-1, keepdim=True).clamp(min=1)
        joined = torch.cat([own, self.peer(peers)], dim=-1)
        offset = self.decoder(
            torch.cat([joined[:, :, None].expand(-1, -1, known.shape[2], -1), known], dim=-1)
        )
        return known[:, :, :, 1:4].mean(dim=-1, keepdim=True) + offset


def dataset(k, a):
    # Dense site panel per forecast origin. Only eligible, observed targets enter the loss.
    dates = k.drop_duplicates("day").sort_values("day")
    n = a["y"].shape[1]
    history = []
    inputs = []
    targets = []
    mask = []
    available = []
    scales = []
    for r in dates.itertuples():
        last = r.last
        start = r.first
        pos = np.minimum(np.arange(50) + start, start + r.n - 1)
        h = a["hist"][last - 671 : last + 1]
        scale = np.maximum(h[-336:].mean(axis=0), 0.1)
        sequence = (h / scale).T.reshape(n, 56, 12)
        history.append(
            np.clip(np.stack([sequence.mean(axis=2), sequence.std(axis=2)], axis=-1), 0, 8)
        )
        ok_peer = (np.isfinite(a["y"][last - 335 : last + 1]).mean(axis=0) >= 0.8) & np.isfinite(
            a["y"][last - 47 : last + 1]
        ).any(axis=0)
        available.append(ok_peer)
        covs = []
        for days in [1, 7, 14, 21]:
            lag = pos - 48 * days
            lag = np.where(lag > last, lag - 48, lag)
            covs.append(np.clip(a["hist"][lag].T / scale[:, None], 0, 8))
        for col in a["calendar"][pos].T:
            covs.append(np.broadcast_to(col, (n, 50)))
        covs.extend(
            [
                (a["weather"][pos].T - 12) / 8,
                np.full((n, 50), np.sin(2 * np.pi * r.day.dayofyear / 365.25)),
                np.full((n, 50), np.cos(2 * np.pi * r.day.dayofyear / 365.25)),
            ]
        )
        inputs.append(np.stack(covs, axis=-1))
        y = a["y"][pos].T / scale[:, None]
        eligible = np.zeros(n, bool)
        eligible[k.loc[k.day.eq(r.day), "j"].to_numpy()] = True
        active = eligible[:, None] & np.isfinite(y) & (np.arange(50)[None, :] < r.n)
        targets.append(np.nan_to_num(y, nan=0))
        mask.append(active)
        scales.append(scale)
    data = [np.stack(v).astype("float32") for v in [history, inputs, targets, mask, available]]
    return dates.reset_index(drop=True), data, np.stack(scales)


def run(study, device):
    out, k, a = load(study)
    dist, _ = geography(out)
    weights = {"self": np.eye(len(dist)), **adjacency(dist, a, study)}
    dates, arrays, scales = dataset(k, a)
    data = [torch.as_tensor(z, device=device) for z in arrays]
    train = np.flatnonzero(dates.split.eq("train"))
    val = np.flatnonzero(dates.split.eq("validation"))
    test = np.flatnonzero(dates.split.eq("test"))
    issues = k[k.split.eq("test")]
    idx = (
        dates.loc[test]
        .reset_index(drop=True)
        .reset_index()
        .set_index("day")["index"]
        .reindex(issues.day)
        .to_numpy()
    )
    js = issues.j.to_numpy()
    levels = torch.tensor(Q, device=device, dtype=torch.float32)
    logs = []
    for name, w in weights.items():
        torch.manual_seed(413)
        rng = np.random.default_rng(413)
        net = Network().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.001)
        w = torch.tensor(w, device=device, dtype=torch.float32)
        best = np.inf

        def step(ix, net=net, w=w):
            past, known, actual, mask, ok = [z[ix] for z in data]
            pred = net(past, known, w, ok)
            error = actual[:, :, :, None] - pred
            loss = torch.maximum(levels * error, (levels - 1) * error).mean(-1)
            return (loss * mask).sum(), mask.sum()

        for epoch in range(96):
            net.train()
            for chunk in np.array_split(rng.permutation(train), max(1, len(train) // 8)):
                loss, count = step(chunk)
                opt.zero_grad()
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                scores = [step(chunk) for chunk in np.array_split(val, max(1, len(val) // 8))]
                metric = float(sum(loss for loss, _ in scores) / sum(count for _, count in scores))
            if metric < best - 1.0e-5:
                best = metric
                chosen = epoch
                state = {n: v.detach().clone() for n, v in net.state_dict().items()}
            elif epoch - chosen >= 7:
                break
        net.load_state_dict(state)
        with torch.no_grad():
            forecasts = [
                net(data[0][i], data[1][i], w, data[4][i]).cpu().numpy()
                for i in np.array_split(test, max(1, len(test) // 8))
            ]
        q = np.concatenate(forecasts)[idx, js] * scales[test][idx, js, None, None]
        q = interp1d(Q, np.sort(q, axis=-1), axis=-1, assume_sorted=True)(LEVELS)
        model = "gnn_" + name
        (out / "distributions").mkdir(exist_ok=True)
        save_predictions(out / "distributions", model, q)
        save_predictions(out, model, q[:, :, 6])
        logs.append(
            dict(
                model=model,
                chosen_epoch=chosen + 1,
                validation_pinball=best,
                parameters=sum(p.numel() for p in net.parameters()),
            )
        )
        print(study, logs[-1], flush=True)
    pd.DataFrame(logs).to_csv(out / "gnn_validation.csv", index=False)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(4)
    for study in sys.argv[1:] or DATES:
        run(study, "cuda" if torch.cuda.is_available() else "cpu")
