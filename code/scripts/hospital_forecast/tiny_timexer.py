"""Small locally trained TimeXer-style transformer with a weekly persistence skip connection."""

import copy
import json

import numpy as np
import torch
from torch import nn
from windows import LENGTH, STAGES, load_inputs, save_predictions, windows


class Block(nn.Module):
    def __init__(self, width, n_exogenous):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.cross = (
            nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True) if n_exogenous else None
        )
        self.norm = nn.LayerNorm(width)
        self.xnorm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * width, width),
        )

    def forward(self, tokens, exogenous):
        x = self.norm(tokens)
        tokens = tokens + self.self_attn(x, x, x, need_weights=False)[0]
        if self.cross is not None:
            g = tokens[:, -1:]
            g = g + self.cross(self.xnorm(g), exogenous, exogenous, need_weights=False)[0]
            tokens = torch.cat([tokens[:, :-1], g], dim=1)
        return tokens + self.ff(tokens)


class TinyTimeXer(nn.Module):
    def __init__(self, horizon, n_exogenous):
        super().__init__()
        width = 32
        self.patch = nn.Linear(24, width)
        self.position = nn.Parameter(torch.randn(1, LENGTH // 24 + 1, width) * 0.02)
        self.global_token = nn.Parameter(torch.zeros(1, 1, width))
        self.ex_projection = nn.Linear(LENGTH + horizon, width) if n_exogenous else None
        self.ex_id = nn.Parameter(torch.zeros(1, n_exogenous, width))
        self.blocks = nn.ModuleList([Block(width, n_exogenous) for _ in range(2)])
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear((LENGTH // 24 + 1) * width, horizon),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.horizon = horizon

    def forward(self, x, exo):
        level = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True).clamp(min=0.03)
        patches = self.patch(((x - level) / sd).unfold(1, 24, 24))
        tokens = (
            torch.cat([patches, self.global_token.expand(len(x), 1, -1)], dim=1) + self.position
        )
        e = self.ex_projection(exo) + self.ex_id if self.ex_projection is not None else None
        for block in self.blocks:
            tokens = block(tokens, e)
        return x[:, -336 : -336 + self.horizon] + sd * self.head(tokens)


def run(study, only=None):
    out, k, a = load_inputs(study)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng_seed = 413
    h = int((k["first"] + k.n - 1 - k["last"]).max())
    last = k["last"].to_numpy()[:, None]
    t = np.minimum(
        k["first"].to_numpy()[:, None] + np.arange(50), (k["first"] + k.n - 1).to_numpy()[:, None]
    )
    valid = np.arange(50) < k.n.to_numpy()[:, None]
    j = k.j.to_numpy()[:, None]
    yt = a["y"][t, j]
    mask = np.isfinite(yt) & valid
    steps = torch.as_tensor(t - last - 1, device=device)
    mask_t = torch.as_tensor(mask, device=device)
    sids = k.j.to_numpy()
    idx_train = np.flatnonzero(k.split.eq("train") & (mask.sum(axis=1) >= 24))
    idx_val = np.flatnonzero(k.split.eq("validation"))
    idx_test = np.flatnonzero(k.split.eq("test"))
    log_file = out / "tiny_validation.json"
    logs = json.loads(log_file.read_text()) if log_file.exists() else {}
    for stage in STAGES[study]:
        if only and stage not in only:
            continue
        torch.manual_seed(rng_seed)
        rng = np.random.default_rng(rng_seed)
        xx, ee = [], []
        for start in range(0, len(k), 512):
            x, e = windows(k.iloc[start : start + 512], a, stage, h)
            xx.append(x)
            if e:
                ee.append(np.stack(list(e.values()), axis=1))
        x = np.concatenate(xx)
        scale = np.maximum(0.1, x[:, -336:].mean(axis=1, keepdims=True))
        x = torch.tensor(x / scale, device=device)
        ex = torch.tensor(np.concatenate(ee), device=device) if ee else None
        y = torch.as_tensor(np.nan_to_num(yt / scale), device=device)
        net = TinyTimeXer(h, 0 if ex is None else ex.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01)

        def pred(ii, net=net, x=x, ex=ex):
            return net(x[ii], None if ex is None else ex[ii]).gather(1, steps[ii])

        def evaluate(ii, net=net, scale=scale, pred=pred):
            net.eval()
            with torch.no_grad():
                return (
                    torch.cat([pred(ii[i : i + 256]) for i in range(0, len(ii), 256)]).cpu().numpy()
                    * scale[ii]
                )

        best = np.inf
        curve = []
        for epoch in range(80):
            net.train()
            order = rng.permutation(idx_train)
            for batch in np.array_split(order, max(1, int(np.ceil(len(order) / 192)))):
                p = pred(batch)
                loss = ((p - y[batch]).abs() * mask_t[batch]).sum() / mask_t[batch].sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            pv = evaluate(idx_val)
            ok = mask[idx_val]
            err = np.bincount(sids[idx_val], np.where(ok, np.abs(pv - yt[idx_val]), 0).sum(axis=1))
            den = np.bincount(sids[idx_val], np.where(ok, yt[idx_val], 0).sum(axis=1))
            score = float(np.mean(err[den > 0] / den[den > 0]))
            curve.append(score)
            if score < best:
                best, state, best_epoch = score, copy.deepcopy(net.state_dict()), epoch
            if epoch - best_epoch >= 6:
                break
        net.load_state_dict(state)
        save_predictions(out, "tiny_" + stage, evaluate(idx_test))
        logs[stage] = {
            "seed": rng_seed,
            "epochs": len(curve),
            "selected_epoch": best_epoch + 1,
            "parameters": sum(p.numel() for p in net.parameters()),
            "validation_equal_site_nmae": curve,
        }
        print(study, stage, logs[stage], flush=True)
        (out / "tiny_validation.json").write_text(json.dumps(logs, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    import sys

    if len(sys.argv) > 1:
        run(sys.argv[1], sys.argv[2:])
    else:
        for study in STAGES:
            run(study)
