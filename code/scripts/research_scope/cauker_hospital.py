"""Small contrastive probe on the published CauKer2M data, with paired hospital transfer."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem
from mobility_demand_panel import DATA_DIR, DEST, freeze_roster
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

OUT = DEST / "cauker"
CORPUS = "datasets/paris-noah/CauKer2M@5e9dc9e5949c083d7096508b563b79f384ab2d52/CauKer2M.parquet"
SEEDS = [27, 28, 29]


def corpus():
    cache = DATA_DIR / "interim/cauker2m_group0_8192.npy"
    if not cache.exists():
        with HfFileSystem().open(CORPUS, "rb", block_size=2**20) as stream:
            table = pq.ParquetFile(stream)
            batch = next(table.iter_batches(batch_size=8192, row_groups=[0]))
            arr = np.asarray(batch.column(0).to_pylist(), dtype="float32")
        # Some distributions store several channels per sample. Use one per source.
        arr = arr.reshape(len(arr), -1, arr.shape[-1])[:, 0]
        assert len(arr) == 8192 and arr.shape[1] >= 84 and np.isfinite(arr).all()
        np.save(cache, arr)
    return np.load(cache)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=8, dilation=4),
            nn.GELU(),
        )

    def forward(self, x):
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-5)
        h = self.conv(x[:, None, :])
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)


def embed(synth, real, seed, mode):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Encoder().cuda()
    if mode != "random":
        data = synth.copy()
        if mode == "shuffled":
            data = np.random.default_rng(seed + 1000).permuted(data, axis=1)
        projector = nn.Linear(64, 48).cuda()
        optim = torch.optim.AdamW([*net.parameters(), *projector.parameters()], lr=0.001)
        shifts = np.arange(42)
        for _ in range(8):
            for ids in np.array_split(rng.permutation(len(data)), 64):
                # Non-overlapping crops of one source series are a positive pair.
                starts = rng.integers(data.shape[1] - 83, size=(len(ids), 1))
                gap = rng.integers(0, data.shape[1] - 83 - starts)
                a = data[ids[:, None], starts + shifts]
                b = data[ids[:, None], starts + 42 + gap + shifts]
                x = torch.from_numpy(np.concatenate([a, b])).cuda()
                z = F.normalize(projector(net(x)), dim=1)
                logits = z @ z.T / 0.15
                logits.fill_diagonal_(-1e4)
                labels = (torch.arange(len(x), device="cuda") + len(ids)) % len(x)
                loss = F.cross_entropy(logits, labels)
                optim.zero_grad()
                loss.backward()
                optim.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate(
            [net(torch.from_numpy(x).cuda()).cpu().numpy() for x in np.array_split(real, 100)]
        )


def inputs():
    train = (
        pd.read_parquet(DEST / "forecasts.parquet")
        .query("day<='2024-12-30'")
        .dropna(subset="hospital_type")
    )
    test = pd.read_parquet(DEST / "replication_2025.parquet")
    f = pd.concat([train, test], ignore_index=True)
    raw = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet").tz_convert(
        "Europe/London"
    )
    y, _ = freeze_roster(raw)
    ix = y.index.get_indexer(f.day)
    site = y.columns.get_indexer(f.site)
    assert (ix >= 43).all() and (site >= 0).all()
    ctx = y.to_numpy()[ix[:, None] + np.arange(-43, -1), site[:, None]]
    miss = ~np.isfinite(ctx)
    assert (miss.sum(1) <= 21).all()
    # Interpolation only inside the historical crop; boundary holes take nearest value.
    ctx = pd.DataFrame(ctx.T).interpolate(limit_direction="both").to_numpy().T.astype("float32")
    med = np.median(ctx, axis=1).clip(0.01)
    x = ctx / med[:, None]
    base = np.column_stack(
        [
            np.log(med),
            np.log(f.chronos / med),
            x[:, -1],
            x[:, -7:].mean(1),
            x.std(1),
            np.abs(np.diff(x)).mean(1),
            np.abs(x[:, 7:] - x[:, :-7]).mean(1),
            miss.mean(1),
            f.weekend_ratio,
            f.night_ratio,
            f.temperature,
            f.rain,
            np.eye(7)[f.day.dt.dayofweek],
            f.holiday,
            f.christmas,
        ]
    )
    # Fixed missing indicators and donor-only median imputation in heads.
    return f, ctx, np.column_stack([base, ~np.isfinite(base)])


def large_miss(f):
    forecast = f.chronos.astype("float64")
    return 5 * (f.actual - forecast).abs() > forecast


def probe(f, features):
    from sklearn.impute import SimpleImputer

    test = f.day.dt.year.eq(2025)
    alarm = large_miss(f)
    output = np.full((len(f), 2), np.nan)
    for trust in f.loc[test, "trust_id"].unique():
        tr = ~test & f.trust_id.ne(trust)
        te = test & f.trust_id.eq(trust)
        assert f.loc[tr, "day"].max() <= pd.Timestamp("2024-12-30")
        for k, learner in enumerate([LogisticRegression(C=0.1, max_iter=600), Ridge(alpha=300)]):
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), learner)
            target = alarm if k == 0 else np.log(f.actual / f.chronos)
            pipe.fit(features[tr], target[tr])
            output[te, k] = (
                pipe.predict_proba(features[te])[:, 1]
                if k == 0
                else f.loc[te, "chronos"] * np.exp(pipe.predict(features[te]).clip(-2, 2))
            )
    assert np.isfinite(output[test]).all()
    return output[test]


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    synth = corpus()
    print("Synthetic source shape", synth.shape, flush=True)
    f, ctx, base = inputs()
    ev = f.loc[
        f.day.dt.year.eq(2025), ["day", "site", "trust_id", "actual", "chronos", "temperature"]
    ].copy()

    def add(key, features):
        ev[[key + "_prob", key + "_load"]] = probe(f, features)

    add("history", base)
    add("lags", np.column_stack([base, ctx / np.median(ctx, axis=1)[:, None].clip(0.01)]))
    for seed in SEEDS:
        for mode in ("random", "shuffled", "cauker"):
            rep = embed(synth, ctx, seed, mode)
            add(f"{mode}_{seed}", np.column_stack([base, rep]))
            print(mode, seed, flush=True)
    ev.to_parquet(OUT / "predictions.parquet", index=False)
    summarize(ev)


def summarize(ev):
    methods = [
        "history",
        "lags",
        *[f"{m}_{s}" for m in ("random", "shuffled", "cauker") for s in SEEDS],
    ]
    alarm = large_miss(ev)
    sites = pd.Index(ev.site.unique())
    dates = pd.date_range("2025-01-01", "2025-12-31")
    trusts = ev.drop_duplicates("site").set_index("site").loc[sites, "trust_id"]
    codes, names = pd.factorize(trusts)
    rng = np.random.default_rng(27)
    n = 1000
    shifts = np.arange(14)
    ix = (rng.integers(len(dates), size=(n, 27))[:, :, None] + shifts).reshape(n, -1)[
        :, : len(dates)
    ] % len(dates)
    w = np.vstack([np.ones(len(dates)), [np.bincount(row, minlength=len(dates)) for row in ix]])
    tw = np.vstack(
        [
            np.ones(len(names)),
            [
                np.bincount(r, minlength=len(names))
                for r in rng.integers(len(names), size=(n, len(names)))
            ],
        ]
    )[:, codes]

    def mat(series):
        return (
            ev.assign(v=series)
            .pivot(index="day", columns="site", values="v")
            .reindex(index=dates, columns=sites)
            .fillna(0)
            .to_numpy()
        )

    def score(a, b):
        num = w @ mat(a)
        den = w @ mat(b)
        valid = den > 0
        return (np.divide(num, den, out=np.zeros_like(num), where=valid) * tw).sum(1) / (
            tw * valid
        ).sum(1)

    demand = {"chronos": 100 * score(abs(ev.actual - ev.chronos), ev.actual)}
    brier = {}
    rows = []
    for name in methods:
        brier[name] = score((ev[name + "_prob"] - alarm) ** 2, np.ones(len(ev)))
        demand[name] = 100 * score(abs(ev[name + "_load"] - ev.actual), ev.actual)
        rows.append(
            dict(
                method=name,
                average_precision=average_precision_score(alarm, ev[name + "_prob"]),
                brier=brier[name][0],
                nmae=demand[name][0],
            )
        )
    rows.append(dict(method="chronos", nmae=demand["chronos"][0]))
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
    comps = []
    for metric, scores in [("brier", brier), ("nmae", demand)]:
        for m in ("random", "shuffled", "cauker"):
            scores[m] = np.mean([scores[f"{m}_{s}"] for s in SEEDS], axis=0)
        for ref in ["history", "lags", "random", "shuffled"] + (
            ["chronos"] if metric == "nmae" else []
        ):
            delta = scores["cauker"] - scores[ref]
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            comps.append(
                dict(
                    metric=metric,
                    reference=ref,
                    cauker=scores["cauker"][0],
                    difference=delta[0],
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(comps).to_csv(OUT / "contrasts.csv", index=False)
    (OUT / "sample.json").write_text(
        json.dumps(
            dict(
                sites=len(sites),
                trusts=len(names),
                days=len(dates),
                site_days=len(ev),
                events=int(alarm.sum()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
