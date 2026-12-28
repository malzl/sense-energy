"""One-hour observation delay, probability of reaching targets and lower-tail losses."""

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

from controls import HERE, equal, inputs, np, pd, performance
from evaluate import rolling, tune_rolling
from learn import features
from matched import mask
from policy import EPOCHS, SEEDS, causality_check, fit, predict, prepare, tensor

# isort: split
from all_blocks import select
from online_dispatch import threshold
from score import summarize


def one_seed(args):
    domain, seed, epochs = args
    _, _, rf, tf = inputs(domain)
    train, test = rf(), tf()
    m, p, y = test
    result = {}
    for lag in (1, 2):
        a, labels, w, b, mu, sd = prepare(train, test, lag)
        e = epochs[lag - 1]
        actions, net = fit(a, labels, w, b, True, seed, (e,))
        causality_check(net, mu, sd, test, lag)
        result["learned_" + str(lag)] = actions[e]
        if lag == 1:
            result["frozen_2"] = predict(net, tensor(features(m, p, y, True, 2), mu, sd))
            causality_check(net, mu, sd, test, 2)
            e = epochs[2]
            actions, _ = fit(mask(a), labels, w, mask(b), True, seed, (e,))
            result["matched_open"] = actions[e]
        print(domain, seed, lag, flush=True)
    return result


def lower(v, w):
    ids = np.argsort(v)
    vw = w[ids]
    cumulative = vw.cumsum()
    q10 = v[ids[np.searchsorted(cumulative, 0.10)]]
    q50 = v[ids[np.searchsorted(cumulative, 0.50)]]
    bottom = np.clip(0.10 - (cumulative - vw), 0.0, vw)
    return dict(p10=q10, median=q50, worst_decile=(v[ids] * bottom).sum() / 0.10)


def compare(domain, sample, m, out):
    w = 1.0 / (m.groupby("j").j.transform("size").to_numpy() * m.j.nunique())
    assert np.isclose(w.sum(), 1.0)

    def metrics(v):
        return {
            "mean": v,
            "zero_pct": 100.0 * (v <= 1e-8),
            **{"at_least_" + str(c) + "_pct": 100.0 * (v >= c - 1e-8) for c in [5, 10, 15]},
        }

    absolute = []
    for name, v in out.items():
        assert v.min() >= -1.0e-8 and np.all(v <= out["oracle"] + 1e-8)
        row = {key: w @ vec for key, vec in metrics(v).items()}
        absolute.append(
            dict(
                domain=domain,
                sample=sample,
                method=name,
                **row,
                **lower(v, w),
                cases=len(m),
                series=m.j.nunique(),
            )
        )
    pairs = []
    for method, ref in [
        ("learned_1", "matched_open"),
        ("learned_1", "rolling_1"),
        ("learned_1", "all_blocks"),
        ("learned_2", "learned_1"),
        ("frozen_2", "learned_1"),
        ("learned_2", "frozen_2"),
        ("learned_2", "matched_open"),
        ("learned_2", "rolling_2"),
        ("learned_2", "all_blocks"),
        ("rolling_2", "rolling_1"),
        ("rolling_1", "fixed_waterfill"),
        ("rolling_2", "fixed_waterfill"),
    ]:
        v, r = out[method], out[ref]
        d = v - r
        left, right = metrics(v), metrics(r)
        # Relative shortfall events are joint paired outcomes; the zero
        # reference is used only to compute a paired interval for each event.
        extra = {
            "falls_short_pct": 100.0 * (d < -1e-8),
            "falls_short_5_pct": 100.0 * (d <= -5.0 + 1e-8),
            "beats_by_5_pct": 100.0 * (d >= 5.0 - 1e-8),
            "expected_shortfall": np.maximum(-d, 0.0),
        }
        left.update(extra)
        right.update({k: np.zeros(len(v)) for k in extra})
        tab = (
            summarize(m, {"candidate": left, "history": right}).query('method=="candidate"').copy()
        )
        tab["domain"], tab["sample"], tab["method"], tab["ref"] = domain, sample, method, ref
        tab["ref_mean"] = tab["mean"] - tab["diff"]
        tab["estimand"] = np.where(tab.metric.isin(extra), "paired_event_or_loss", "difference")
        pairs.append(tab)
    return pd.DataFrame(absolute), pd.concat(pairs, ignore_index=True)


def run(domain, workers):
    tr, vf, _, tf = inputs(domain)
    val = vf()
    a, labels, w, b, mu, sd = prepare(tr(), val, 2)
    draws, net = fit(a, labels, w, b, True, SEEDS[0], EPOCHS)
    causality_check(net, mu, sd, val, 2)
    table = pd.DataFrame(
        [
            dict(epochs=t, mean=equal(val[0], performance(val[2], v)), cases=len(val[0]))
            for t, v in draws.items()
        ]
    )
    table["chosen"] = False
    table.loc[table["mean"].idxmax(), "chosen"] = True
    table.to_csv(HERE / f"delayed_validation_{domain}.csv", mode="x", index=False)
    del a, labels, w, b

    def chosen(name):
        df = pd.read_csv(HERE / f"{name}_validation_{domain}.csv")
        return df[df.chosen]

    first = chosen("policy")
    epochs = (
        int(first[first.condition].iloc[0].epochs),
        int(table[table.chosen].iloc[0].epochs),
        int(chosen("matched").iloc[0].epochs),
    )
    second = tune_rolling(domain, val, 2)
    print(domain, "lag 2 validation", epochs, second.to_dict(), flush=True)
    tasks = [(domain, seed, epochs) for seed in SEEDS]
    if workers == 1:
        fitted = [one_seed(args) for args in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            fitted = list(pool.map(one_seed, tasks))
    m, p, y = tf()
    out = {name: performance(y, np.mean([f[name] for f in fitted], axis=0)) for name in fitted[0]}
    out["oracle"] = threshold(y, 0.2)
    out["all_blocks"] = select(p, y)[:, 0]
    for lag, cfg in [(1, chosen("rolling").iloc[0]), (2, second)]:
        centre = p.mean(1) if cfg.stat == "mean" else np.median(p, axis=1)
        actions = rolling(centre, y, cfg.alpha, cfg.rho, lag)
        changed = y[:48].copy()
        changed[np.triu_indices(48, 1 - lag)] = 1.0e3
        pred = rolling(centre[:48], changed, cfg.alpha, cfg.rho, lag)
        np.testing.assert_array_equal(actions[np.tril_indices(48)], pred[np.tril_indices(48)])
        out["rolling_" + str(lag)] = performance(y, actions)
        if lag == 1:
            out["fixed_waterfill"] = performance(y, rolling(centre, y, 0.0, 0.0))
    masks = {"full": np.ones(len(m), bool)}
    if domain == "nhs":
        masks["acute"] = m.acute.to_numpy()
    results = [
        compare(domain, name, m.loc[sel], {k: v[sel] for k, v in out.items()})
        for name, sel in masks.items()
    ]
    absolute, paired = [pd.concat(items, ignore_index=True) for items in zip(*results, strict=True)]
    original = pd.read_csv(HERE / f"matched_results_{domain}.csv")
    for r in original.itertuples():
        ref = "matched_open" if r.ref == "matched_open" else "rolling_1"
        val = paired[
            (paired["sample"] == r.sample)
            & (paired.ref == ref)
            & (paired.method == "learned_1")
            & (paired.metric == "mean")
        ].iloc[0]
        np.testing.assert_allclose(
            [r.mean, r.diff, r.low, r.high],
            [val["mean"], val["diff"], val.low, val.high],
            rtol=0.0,
            atol=1.0e-8,
        )
    print(absolute.round(3).to_string(index=False), flush=True)
    absolute.to_csv(HERE / f"tails_{domain}.csv", mode="x", index=False)
    paired.to_csv(HERE / f"pairs_{domain}.csv", mode="x", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
