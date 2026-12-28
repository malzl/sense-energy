"""Simulate intraday observations from past issued scenario sets. No score, label,
or realised target enters selection or fitting. Model architecture shared with the supervised check.
"""

import train as fitted
from train import *

CACHE = Path(os.environ["RUN_CACHE"])


def simulated(meta, h, seed, distinct=False):
    # Choose one trajectory as pseudo-truth and build the input from the other 27.
    rng = np.random.default_rng(seed)
    n, m, d = h.shape
    drawn = rng.integers(0, m, size=n)
    rows = np.arange(n)
    yy = h[rows, drawn]
    ii = np.tile(np.arange(m - 1), (n, 1))
    ii += ii >= drawn[:, None]
    if distinct:
        # Public forecasts repeat the same source day. Remove every copy of a draw.
        keep = np.any(h != yy[:, None, :], axis=2)
        count = keep.sum(1)
        pick = np.floor((np.arange(m - 1) + 0.5) * count[:, None] / (m - 1)).astype(int)
        idx = np.argsort(~keep, axis=1, kind="stable")
        ii = idx[rows[:, None], pick]
        assert np.all(count > 0) and np.all(keep[rows[:, None], ii])
    hh = h[rows[:, None], ii]
    assert not (ii == drawn[:, None]).any()
    f = get_features(meta, yy, hh)
    freq = d // 24
    f["target"] = np.stack([yy[:, (o + lead) * freq - 1] for o in ORIGINS for lead in LEADS], 1)
    return {k: v.astype("float32") for k, v in f.items() if k in ("x", "anchor", "scale", "target")}


def run(task, draws=3):
    meta, tr, va, elig = trainidx(task)
    h = load(task, "train", "daily")
    distinct = bool(os.environ.get("REMOVE_COPIES"))
    if distinct:
        informative = np.any(np.any(h != h[:, :1, :], axis=2), axis=1)
        tr, va, elig = (ix[informative[ix]] for ix in (tr, va, elig))
        loc = informative.cumsum() - 1
        tr, va, elig = (loc[ix] for ix in (tr, va, elig))
        meta = meta.iloc[informative].reset_index(drop=True)
        h = h[informative]
    fitted.task = task + ("_distinct" if distinct else "_replay")
    fitted.cache = CACHE
    fitted.meta = pd.concat([meta] * draws, ignore_index=True)
    rep = lambda ix: np.concatenate([ix + len(meta) * i for i in range(draws)])
    fitted.tr, fitted.va, fitted.elig = map(rep, (tr, va, elig))
    seq = [simulated(meta, h, s, distinct) for s in SEEDS[:draws]]
    fitted.f = {k: np.concatenate([s[k] for s in seq]) for k in seq[0]}
    del seq
    print(task, "draws", draws, flush=True)
    jobs = [("transport", seed, None) for seed in SEEDS]
    with mp.get_context("fork").Pool(3) as pool:
        v = pd.DataFrame(sum(pool.map(fitted.train, jobs), []))
        v.to_csv(ROOT / "fits" / f"{fitted.task}.csv", index=False)
        best = v.groupby("epoch").crps.mean().idxmin()
        pool.map(fitted.train, [("transport", seed, int(best)) for seed in SEEDS])
    del fitted.f


if __name__ == "__main__":
    configure()
    for task in sys.argv[1:]:
        run(task)
