"""Fresh day-ahead estimates on the original v2 split. Run from the repository root."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "code/scripts/hospital_forecast_v2"))
from common import LEVELS, load_cases, load_panel  # noqa: E402
from trees import (  # noqa: E402
    LONG,
    MAX_TREES,
    PARAMS,
    PATIENCE,
    QUANTILES,
    WITH_TEMP,
    Features,
    finish,
    temperature_features,
)

DEST = HERE / "private"
DEST.mkdir(exist_ok=True)


def prepare():
    a, _ = load_panel()
    cases = load_cases(1)
    pos = np.flatnonzero(cases.eligible & cases.split.isin(["train", "validation", "test"]))
    c = cases.iloc[pos].reset_index(drop=True)
    X, L, y = Features(a, 1).build(c)
    temp = temperature_features(cases, pos, c, "issued", 1)
    X = np.column_stack([X, temp]).astype(np.float32)
    assert X.shape == (len(c) * 48, len(WITH_TEMP))
    for split in ("train", "validation", "test"):
        take = c.split.eq(split).to_numpy()
        if split != "test":
            take &= c.usable.to_numpy()
        rows = np.repeat(take, 48)
        if split != "test":
            rows &= np.isfinite(y)
            np.save(DEST / f"{split}_y.npy", y[rows].astype(np.float32))
        else:
            np.save(DEST / "scale.npy", L[take])
            np.save(DEST / "keys.npy", c.loc[take, ["j", "first", "last"]].to_numpy())
        np.save(DEST / f"{split}.npy", X[rows])
        print(split, rows.sum(), flush=True)


def one_tree(alpha):
    import lightgbm as lgb

    def dataset(split, ref=None):
        return lgb.Dataset(
            np.asfortranarray(np.load(DEST / f"{split}.npy")),
            label=np.load(DEST / f"{split}_y.npy"),
            feature_name=WITH_TEMP,
            reference=ref,
        )

    tr = dataset("train")
    va = dataset("validation", tr)
    fit = lgb.train(
        {**PARAMS, "num_threads": 4, "alpha": float(alpha)},
        tr,
        MAX_TREES,
        valid_sets=[va],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )
    q = fit.predict(np.load(DEST / "test.npy"), num_threads=4)
    print(alpha, fit.best_iteration, flush=True)
    return q, fit.best_iteration


def static():
    with ProcessPoolExecutor(7) as workers:
        pred, rounds = zip(*workers.map(one_tree, QUANTILES), strict=True)
    q = finish(np.column_stack(pred), np.load(DEST / "scale.npy"))
    assert np.isfinite(q).all()
    np.save(DEST / "tree.npy", q)
    (HERE / "tree_fit.json").write_text(
        json.dumps(dict(zip(map(str, QUANTILES), rounds, strict=True)), indent=2)
    )


def neural(weather):
    import torch
    from torch import nn

    torch.manual_seed(413)
    torch.set_num_threads(4)
    n = len(WITH_TEMP if weather else LONG)
    x = np.load(DEST / "train.npy")[:, :n]
    mu = np.nanmean(x, 0, dtype=np.float64)
    sd = np.nanstd(x, 0, dtype=np.float64).clip(min=1e-5)

    def transform(v):
        xv = v[:, :n]
        z = np.clip((xv - mu) / sd, -8, 8)
        return torch.from_numpy(
            np.column_stack([np.nan_to_num(z), ~np.isfinite(xv)]).astype(np.float32)
        )

    X = transform(x)
    V = transform(np.load(DEST / "validation.npy"))
    y = torch.from_numpy(np.load(DEST / "train_y.npy"))[:, None]
    val = torch.from_numpy(np.load(DEST / "validation_y.npy"))[:, None]
    tau = torch.tensor(LEVELS, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(X.shape[1], 128),
        nn.SiLU(),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Linear(64, len(tau)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)

    def loss(a, b):
        err = b - model(a)
        return torch.maximum(tau * err, (tau - 1) * err).mean()

    log = []
    arm = "nn_weather" if weather else "nn_calendar"
    for epoch in range(1, 41):
        for ix in torch.randperm(len(X)).split(8192):
            opt.zero_grad()
            loss(X[ix], y[ix]).backward()
            opt.step()
        with torch.no_grad():
            v = loss(V, val).item()
        log.append(v)
        if v == min(log):
            best = epoch
            weights = {key: x.detach().clone() for key, x in model.state_dict().items()}
        print(arm, epoch, v, flush=True)
        if epoch - best >= 5:
            break
    model.load_state_dict(weights)
    with torch.no_grad():
        raw = torch.cat(
            [model(x) for x in transform(np.load(DEST / "test.npy")).split(16384)]
        ).numpy()
    q = np.maximum(
        0,
        np.sort(raw, axis=1).reshape(-1, 48, len(tau)) * np.load(DEST / "scale.npy")[:, None, None],
    )
    assert np.isfinite(q).all()
    np.save(DEST / f"{arm}.npy", q)
    (HERE / f"{arm}_fit.json").write_text(
        json.dumps(
            dict(
                best_epoch=best,
                validation_loss=log,
                features=(WITH_TEMP if weather else LONG),
                seed=413,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    prepare()
    with ProcessPoolExecutor(2) as workers:
        fits = [workers.submit(neural, x) for x in (False, True)]
        static()
        for fit in fits:
            fit.result()
