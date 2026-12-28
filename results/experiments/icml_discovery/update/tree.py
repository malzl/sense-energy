"""Chronological LightGBM baselines for intraday CRPS. Quantile interpolation across 13 fitted levels."""

import multiprocessing as mp
import lightgbm as lgb
from common import *
import os, time
from pathlib import Path

CACHE = Path(os.environ["RUN_CACHE"])


def fit(job):
    mode, q = job
    x = t[mode].reshape(len(meta) * NT, -1)
    h = f[mode].reshape(len(f["target"]) * NT, -1)
    y = t["target"].ravel()
    if mode == "x":
        y = (y - t["anchor"][:, :, 0].ravel()) / t["scale"].ravel()
    wt = np.repeat(weights(meta), NT)
    if mode == "x":
        wt = wt * np.maximum(0.001, t["scale"].ravel())
    cfg = dict(
        objective="quantile",
        alpha=q,
        learning_rate=0.07,
        num_leaves=31,
        num_threads=1,
        max_bin=63,
        feature_fraction=0.85,
        min_data_in_leaf=60,
        verbosity=-1,
        seed=103,
        force_col_wise=True,
    )
    a, b = index(tr), index(va)

    def data(i, ref=None):
        return lgb.Dataset(x[i], label=y[i], weight=wt[i], reference=ref)

    start = time.time()
    ds = data(a)
    m = lgb.train(
        cfg,
        ds,
        num_boost_round=180,
        valid_sets=[data(b, ds)],
        callbacks=[lgb.early_stopping(18, verbose=False)],
    )
    it = m.best_iteration
    model = lgb.train(cfg, data(index(elig)), num_boost_round=it)
    pred = model.predict(h, num_threads=1)
    if mode == "x":
        pred = f["anchor"][:, :, 0].ravel() + pred * f["scale"].ravel()
    print(task, mode, round(q, 3), it, round(time.time() - start, 1), flush=True)
    return pred, it


if __name__ == "__main__":
    task = sys.argv[1]
    meta, tr, va, elig = trainidx(task)
    _, t = dataset(task, "train")
    _, f = dataset(task, "test")
    with mp.get_context("fork").Pool(int(sys.argv[2])) as pool:
        for mode in ("x", "raw"):
            res = pool.map(fit, [(mode, q) for q in TAU[::2]])
            y = np.sort(np.array([r[0] for r in res]).T, 1)
            pred = np.empty((len(y), 25))
            pred[:, ::2] = y
            pred[:, 1::2] = (y[:, 1:] + y[:, :-1]) / 2
            np.save(
                CACHE / f"{task}_tree_{mode}.npy", pred.reshape(-1, NT, len(TAU)).astype("float32")
            )
            pd.DataFrame(dict(tau=TAU[::2], iterations=[r[1] for r in res])).to_csv(
                ROOT / "fits" / f"{task}_tree_{mode}.csv", index=False
            )
