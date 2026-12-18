"""Development test of learned historical scenario updates. CPU only."""

import numpy as np
import pandas as pd
from experiments import OUT, SOURCES, boot, collect, member_crps
from headroom import base, targets


def serialize(args):
    dates, y, active, first, j = args
    test, ii, t, fc = base(dates, y, active, first)
    h = y.shape[1]
    return test, dict(
        hist=t[ii, :h],
        fc=fc[ii, :h],
        direct=fc[ii, h:],
        current=fc[test, :h],
        next=fc[test, h:],
        actual=t[test, :h],
        same=(dates.dayofweek.to_numpy()[test, None] == dates.dayofweek.to_numpy()[ii]),
        work=(dates.dayofweek.to_numpy()[test, None] < 5) == (dates.dayofweek.to_numpy()[ii] < 5),
        age=test[:, None] - ii,
    )


def features(x, limit=28):
    a = x["hist"][:, :limit]
    b = x["fc"][:, :limit]
    f = x["current"][:, None, :]
    u = a - b
    d = f - b
    e = u.mean(-1, keepdims=True)
    s = np.maximum(u.std(axis=(1, 2), keepdims=True), 0.005)

    def rms(r):
        return np.mean(r**2, axis=-1) ** 0.5

    def summary(y):
        return np.stack(
            (
                y.mean(-1),
                y.std(-1),
                y.max(-1),
                y.min(-1),
                rms(np.diff(y, axis=-1)),
                abs(np.diff(y, axis=-1)).max(-1),
            ),
            axis=-1,
        )

    ca = summary(a)
    cb = summary(b)
    cf = summary(f)
    cd = summary(d)
    cr = summary(u)
    da = targets(a)
    r = da - x["direct"][:, :limit]
    q = x["next"][:, None]
    direct = q + r
    z = f + u
    rz = targets(z.clip(min=0))
    extras = np.stack(
        [
            x["age"][:, :limit] / 56,
            x["same"][:, :limit],
            x["work"][:, :limit],
            np.log(s[..., 0]) + 2 + 0 * e[..., 0],
        ],
        -1,
    )
    feat = np.concatenate(
        [
            extras,
            (ca - cb) / s,
            cd / s,
            cr / s,
            ca,
            cb,
            (cf - cb) / s,
            (direct - rz) / s,
            (da - da.mean(axis=1, keepdims=True)) / s,
            (cf + 0 * ca),
            (ca - ca.mean(1, keepdims=True)) / s,
        ],
        axis=-1,
    ).clip(-8, 8)

    def centered(v):
        return v - v.mean(axis=-1, keepdims=True)

    def low(y):
        p = np.pad(y, ((0, 0), (0, 0), (2, 2)), mode="edge")
        return sum(p[:, :, k : k + y.shape[-1]] for k in range(5)) * 0.2

    # Corrections operate on an archived scenario and its forecast discrepancy.
    xbasis = np.stack(
        [
            0 * u + s,
            0 * u + e,
            centered(u),
            centered(d),
            centered(low(u)),
            centered(low(d)),
            centered(f) + 0 * u,
            0 * u + d.mean(axis=-1, keepdims=True),
        ],
        -1,
    )
    return dict(
        x=feat,
        z=z,
        b=xbasis,
        s=s,
        y=x["actual"],
        direct=direct,
        yy=targets(x["actual"]),
        raw=a,
        rz=rz,
    )


def arrays(source, limit=28):
    day, j, g, x = collect(source, serialize)
    h = []
    for lo in range(0, len(day), 512):
        h.append(
            {
                k: v.astype("float32")
                for k, v in features({k: w[lo : lo + 512] for k, w in x.items()}, limit).items()
            }
        )
    return day, j, g, {k: np.concatenate([c[k] for c in h]) for k in h[0]}


def tensorcrps(z, y):
    n = z.shape[1]
    w = (2 * torch.arange(n, dtype=torch.float32) + 1 - n) / n
    return ((z - y[:, None]).abs() - z.sort(1)[0] * w[None, :, None]).mean(1)


def funcs(z):
    p = z.amax(2)
    a = z.mean(2)
    return torch.stack(
        [
            a,
            p,
            z.diff(dim=-1).abs().amax(2),
            (z[:, :, 2:] - z[:, :, :-2]).abs().amax(2),
            p - z.amin(2),
            p - a,
        ],
        -1,
    )


def train(trainset, test, mode, seed=13, epochs=10):
    torch.manual_seed(seed)
    n = trainset["x"].shape[-1]
    net = torch.nn.Sequential(
        torch.nn.Linear(n, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 8),
    )
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)

    def run(x):
        a = net(x["x"])
        if mode == "scalar":
            z = (x["direct"] + a[:, :, :6] * x["s"]).relu()
            return z, (tensorcrps(z, x["yy"]) / (x["s"][:, 0] + 0.02)).mean()
        z = (x["z"] + (x["b"] * a[:, :, None, :]).sum(-1)).relu()
        level = tensorcrps(z, x["y"]).mean(-1)
        vals = funcs(z)
        s = tensorcrps(vals[:, :, :3], x["yy"][:, :3])
        loss = level if mode == "slot" else (level + (s[:, 0] + s[:, 1] + 2 * s[:, 2]) / 4.0) * 0.5
        return z, (loss / (x["s"][:, 0, 0] + 0.02)).mean()

    for _ in range(epochs):
        for idx in torch.randperm(len(trainset["x"])).split(128):
            opt.zero_grad()
            z, loss = run({k: v[idx] for k, v in trainset.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
    with torch.no_grad():
        return torch.cat(
            [
                run({k: v[i : i + 256] for k, v in test.items()})[0]
                for i in range(0, len(test["x"]), 256)
            ]
        ).numpy()


def scores(z, ds, scalar=False):
    a = member_crps(z if scalar else targets(z), ds["yy"])
    slot = np.full(len(z), np.nan) if scalar else member_crps(z, ds["y"]).mean(1)
    return np.column_stack([a, slot])


def pilot():
    data = {s: arrays(s) for s in SOURCES}
    global torch
    import torch

    torch.set_num_threads(1)
    rows = []

    def convert(x, mask):
        return {k: torch.from_numpy(v[mask]) for k, v in x.items()}

    for source, (day, j, g, x) in data.items():
        split = day.min() + 220
        fit = day < split - 1
        evalset = day >= split
        xx = {k: v[evalset] for k, v in x.items()}
        scores_by_model = {}
        for tag, path in [("direct", xx["direct"]), ("residual", xx["z"]), ("history", xx["raw"])]:
            scores_by_model[tag] = scores(path.clip(min=0), xx, tag == "direct")
        for mode in ("scalar", "joint", "slot"):
            z = train(convert(x, fit), convert(x, evalset), mode)
            scores_by_model[mode] = scores(z, xx, mode == "scalar")
            print(source, mode, len(z), flush=True)
        for tag in ["joint", "scalar"]:
            # Apply the SENSE fit without any retraining to the public archives.
            if source == "sense":
                continue
            d, _, _, inputs = data["sense"]
            z = train(convert(inputs, d < d.min() + 219), convert(x, evalset), tag)
            scores_by_model["transfer_" + tag] = scores(z, xx, tag == "scalar")
        m = list(scores_by_model)
        v = np.stack(list(scores_by_model.values()), axis=1)
        sites, b = boot(v.reshape(len(v), -1), day[evalset], j[evalset], g[evalset], draws=1500)
        sites = sites.reshape(-1, len(m), 7)
        b = b.reshape(-1, len(m), 7)
        metrics = ["mean", "peak", "ramp", "two_step", "range", "excess", "slot"]
        print(
            pd.DataFrame(100 * sites.mean(0), index=m, columns=metrics).round(3).to_string(),
            flush=True,
        )
        for ref in ("direct", "residual", "scalar", "slot"):
            r = m.index(ref)
            for k, model in enumerate(m):
                for i, metric in enumerate(metrics):
                    if not np.isfinite(sites[:, [r, k], i]).all():
                        continue
                    gain = 100 * (1 - sites[:, k, i].mean() / sites[:, r, i].mean())
                    ll, hi = np.percentile(100 * (1 - b[:, k, i] / b[:, r, i]), [2.5, 97.5])
                    rows.append(
                        dict(
                            source=source,
                            metric=metric,
                            model=model,
                            reference=ref,
                            cases=len(v),
                            sites=len(sites),
                            crps=100 * sites[:, k, i].mean(),
                            gain=gain,
                            low=ll,
                            high=hi,
                            wins=(sites[:, k, i] < sites[:, r, i]).sum(),
                        )
                    )
        pd.DataFrame(rows).to_csv(OUT / "transport.csv", index=False)


if __name__ == "__main__":
    pilot()
