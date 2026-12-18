"""Matched labels and nested histories. Rotate exposure and forecast time independently."""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from experiments import member_crps
from exposure import OUT, SHIFTS, assign, boot, network, samples
from sklearn.metrics import roc_auc_score

ARMS = ["prior_early", "exact_early", "prior_late", "exact_late"]
ORIGINS = [0, 1, 7, 15]


def expand(raw, origin):
    """Right-align inputs with NaNs. Exactly 48 labels. The gap receives no loss."""
    assert 0 <= origin <= 15
    a = torch.full((len(raw), 351 + 63), float("nan"), dtype=raw.dtype)
    a[:, 15 - origin : 351] = raw[:, : 336 + origin]
    a[:, 351 + 15 - origin : 351 + 63 - origin] = raw[:, -48:]
    return a


def experiments(x):
    labels = list(SHIFTS)
    exact = x[:, labels.index("exact")]
    prior = x[:, labels.index("prior")]
    return torch.stack([expand(v, i) for i in [0, 15] for v in (prior, exact)], dim=1), exact


@torch.inference_mode()
def score(net, case, scale, origins):
    net.eval()
    out = []
    y = case[:, -48:].numpy().astype(float)
    for offset in origins:
        c = expand(case, offset)[:, :351]
        q = (
            torch.cat(
                [
                    net(context=b).quantile_preds[:, :, 15 - offset : 63 - offset]
                    for b in c.split(64)
                ]
            )
            .numpy()
            .astype(float)
        )
        assert np.isfinite(q).all()
        draws = np.repeat(q, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=1)
        cr = member_crps(draws, y)
        median = abs(y - q[:, 4])
        cover = ((q[:, 0] <= y) & (q[:, 8] >= y)).astype(float)
        spread = q[:, 8] - q[:, 0]
        out.append(
            np.column_stack(
                [cr.mean(1) / scale, median.mean(1) / scale, cover.mean(1), spread.mean(1) / scale]
            )
        )
    return np.stack(out, 1)


def train(net, x, scale, seed, lr, doses, origins):
    bank, exact = experiments(x)
    before = score(net, exact, scale, origins)
    results = np.empty((len(doses), len(x), 4, len(origins), 4))
    plan = assign(len(x), 4, seed)
    t0 = time.monotonic()
    for r, rotation in enumerate(plan):
        torch.manual_seed(seed)
        local = copy.deepcopy(net)
        opt = torch.optim.AdamW(local.parameters(), lr=lr, foreach=True)
        a = bank[torch.arange(len(x)), torch.tensor(rotation)]
        for ep in range(1, max(doses) + 1):
            local.train()
            for b in a[torch.randperm(len(a))].split(32):
                opt.zero_grad(set_to_none=True)
                loss = local(context=b[:, :351], target=b[:, 351:]).loss
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
                opt.step()
            if ep in doses:
                v = score(local, exact, scale, origins)
                results[doses.index(ep), np.arange(len(a)), rotation] = v
        print("matched labels", r + 1, round(time.monotonic() - t0), flush=True)
        del local, opt
    return before, results


def summarize(day, j, g, base, z, origins):
    a = np.concatenate([z, base[:, None]], axis=1)
    site, b = boot(a.reshape(len(day), -1), day, j, g, draws=2000, block=28)
    site = site.reshape(-1, *a.shape[1:])
    b = b.reshape(-1, *a.shape[1:])
    names = ARMS + ["frozen"]
    mean = site.mean(0)
    rows = []
    for k, name in enumerate(names):
        for h, o in enumerate(origins):
            for m, metric in enumerate(["crps", "mae", "coverage", "width"]):
                for ref, origin in [(k, 0), (k, len(origins) - 1), (0, h), (2, h), (4, h)]:
                    if ref == k and h == origin:
                        continue
                    v = mean[k, h, m]
                    d = mean[ref, origin, m]
                    gain = 100 * (1 - v / d)
                    lo, hi = np.percentile(
                        100 * (1 - b[:, k, h, m] / b[:, ref, origin, m]), [2.5, 97.5]
                    )
                    rows.append(
                        dict(
                            arm=name,
                            origin=o,
                            metric=metric,
                            ref=names[ref],
                            ref_origin=origins[origin],
                            avg=v,
                            baseline=d,
                            gain=gain,
                            low=lo,
                            high=hi,
                            wins=(site[:, k, h, m] < site[:, ref, origin, m]).sum(),
                        )
                    )

    # Difference in differences. Positive means seeing the same labels at the early
    # origin confers a greater advantage there than at the late origin.
    def effect(v):
        return (v[:, 0, 0, 0] - v[:, 1, 0, 0]) - (v[:, 0, -1, 0] - v[:, 1, -1, 0])

    diff = effect(site)
    lo, hi = np.percentile(effect(b), [2.5, 97.5])
    rows.append(
        dict(
            arm="exact_early",
            origin=0,
            metric="interaction",
            ref="prior_early",
            ref_origin=origins[-1],
            avg=diff.mean(),
            baseline=0.0,
            gain=np.nan,
            low=lo,
            high=hi,
            wins=(diff > 0).sum(),
        )
    )
    return pd.DataFrame(rows).drop_duplicates()


def diagnose(base, z):
    rows = []
    for direction, i, k in [("early", 0, 0), ("late", 2, -1)]:
        pair = z[:, i : i + 2, :, 0].clip(min=1e-8)
        prior = base[:, :, 0].clip(min=1e-8)
        truth = np.broadcast_to([0, 1], (len(z), 2))
        log = np.log(pair)
        diff = log[:, :, -1] - log[:, :, 0]
        ref = np.log(prior[:, -1]) - np.log(prior[:, 0])
        sign = 1 if k == 0 else -1
        for method, value in [
            ("negative_loss", -log[:, :, k]),
            ("relative_loss", np.log(prior[:, k, None]) - log[:, :, k]),
            ("revision", diff * sign),
            ("net_revision", (diff - ref[:, None]) * sign),
        ]:
            rows.append(
                dict(
                    target=direction, method=method, auc=roc_auc_score(truth.ravel(), value.ravel())
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["sense", "uci"], default="sense")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    day, j, g, x, scale = samples(args.source)
    net = network(args.threads)
    doses = [1, 4, 16]
    base, r = train(net, x, scale, args.seed, args.lr, doses, ORIGINS)
    a = []
    b = []
    for d, v in zip(doses, r, strict=True):
        a.append(summarize(day, j, g, base, v, ORIGINS).assign(dose=d))
        b.append(diagnose(base, v).assign(dose=d))
    OUT.mkdir(exist_ok=True, parents=True)
    tag = f"{args.source}_{args.seed}_{args.lr}"
    res = pd.concat(a)
    res.to_csv(OUT / f"origins_{tag}.csv", index=False)
    pd.concat(b).to_csv(OUT / f"audit_{tag}.csv", index=False)
    print(
        res[
            (res.metric == "crps")
            & (res.ref == res.arm)
            & (res.ref_origin == 0)
            & (res.origin == 15)
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
