"""Same two score functions and optimiser. Mask observed inputs before fitting."""

import sys

from controls import HERE, equal, inputs, np, pd, performance
from policy import BASE_DIM, EPOCHS, SEEDS, fit, prepare

# isort: split
from evaluate import rolling
from score import summarize


def mask(batch):
    xs, prior = batch
    copy = xs.clone()
    copy[:, :, BASE_DIM:] = 0.0
    return copy, prior


def run(domain):
    train, val, refit, test = inputs(domain)
    mv, pv, yv = val()
    a, labels, w, b, _, _ = prepare(train(), (mv, pv, yv))
    predictions, _ = fit(mask(a), labels, w, mask(b), True, SEEDS[0], EPOCHS)
    table = pd.DataFrame(
        [
            dict(epochs=t, mean=equal(mv, performance(yv, v)), cases=len(mv))
            for t, v in predictions.items()
        ]
    )
    table["chosen"] = False
    table.loc[table["mean"].idxmax(), "chosen"] = True
    table.to_csv(HERE / f"matched_validation_{domain}.csv", mode="x", index=False)
    epoch = int(table[table.chosen].iloc[0].epochs)
    del a, labels, w, b
    original = pd.read_csv(HERE / f"policy_validation_{domain}.csv")
    selected = int(original[original.chosen & original.condition].iloc[0].epochs)
    m, p, y = test()
    a, labels, w, b, _, _ = prepare(refit(), (m, p, y))
    roll = pd.read_csv(HERE / f"rolling_validation_{domain}.csv")
    cfg = roll[roll.chosen].iloc[0]
    centre = p.mean(1) if cfg.stat == "mean" else np.median(p, axis=1)
    results = {"rolling": performance(y, rolling(centre, y, cfg.alpha, cfg.rho))}
    for name, e, x, z in [
        ("matched_open", epoch, mask(a), mask(b)),
        ("conditioned_policy", selected, a, b),
    ]:
        actions = []
        for seed in SEEDS:
            draws, _ = fit(x, labels, w, z, True, seed, (e,))
            actions.append(draws[e])
        results[name] = performance(y, np.mean(actions, axis=0))
        print(domain, name, e, equal(m, results[name]), flush=True)
    masks = {"full": np.ones(len(m), bool)}
    if domain == "nhs":
        masks["acute"] = m.acute.to_numpy()
    tables = []
    for key, sel in masks.items():
        for ref in ("matched_open", "rolling"):
            data = {
                k: {"reduction": results[v][sel]}
                for k, v in [("history", ref), ("conditioned_policy", "conditioned_policy")]
            }
            result = summarize(m[sel], data).query('method=="conditioned_policy"').copy()
            result["domain"], result["sample"], result["ref"] = domain, key, ref
            result["ref_mean"] = result["mean"] - result["diff"]
            tables.append(result)
    overall = pd.concat(tables, ignore_index=True)
    print(
        overall[["domain", "sample", "ref", "mean", "ref_mean", "diff", "low", "high"]].to_string(
            index=False
        ),
        flush=True,
    )
    overall.to_csv(HERE / f"matched_results_{domain}.csv", mode="x", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
