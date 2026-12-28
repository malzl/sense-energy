"""Refit after validation, evaluate chronologically, release aggregate summaries only."""

import sys
import time

from controls import BASE, HERE, equal, forecast_controls, inputs, njit, np, pd, performance
from learn import apply, features, fit
from policy import SEEDS, causality_check, prepare
from policy import fit as policy_fit

# isort: split
# controls adds the earlier dispatch directory before these imports.
from all_blocks import select
from online_dispatch import forward, threshold
from order_and_delay import delayed
from score import summarize


@njit
def rolling(profile, y, a, rho, lag=1):
    # Forecast the rest of the day by correcting the mean using the last
    # available forecast error. Recalculate the optimal continuous dispatch
    # for the remaining horizon, regardless of earlier residual maxima.
    n, t = y.shape
    out = np.zeros_like(y)
    for j in range(n):
        tank = 0.8
        ranked = np.empty(t)
        for i in range(t):
            if tank <= 0.0:
                break
            shift = 0.0 if i < lag else a * (y[j, i - lag] - profile[j, i - lag])
            current = max(0.0, profile[j, i] + shift)
            count = 0
            for s in range(i, t):
                level = max(0.0, profile[j, s] + shift)
                k = count
                while k > 0 and ranked[k - 1] < level:
                    ranked[k] = ranked[k - 1]
                    k -= 1
                ranked[k] = level
                count += 1
                shift *= rho
            floor = max(0.0, ranked[0] - 0.2)
            total = 0.0
            for k in range(count):
                total += ranked[k]
                floor = max(floor, (total - tank) / (k + 1))
            amount = max(0.0, min(0.2, tank, current - floor))
            out[j, i] = amount
            tank -= amount
    return out


def tune_rolling(domain, validation, lag=1):
    m, p, y = validation
    rows = []
    for stat, f in [("mean", p.mean(1)), ("median", np.median(p, axis=1))]:
        for alpha, rho in [(0.0, 0.0)] + [
            (a, r) for a in (0.25, 0.5, 0.75, 1.0) for r in (0.0, 0.6, 0.9, 0.98)
        ]:
            v = performance(y, rolling(f, y, alpha, rho, lag))
            rows.append(dict(stat=stat, alpha=alpha, rho=rho, cases=len(m), mean=equal(m, v)))
    table = pd.DataFrame(rows)
    table["chosen"] = False
    table.loc[table["mean"].idxmax(), "chosen"] = True
    prefix = "rolling" if lag == 1 else "delayed_rolling"
    table.to_csv(HERE / f"{prefix}_validation_{domain}.csv", index=False, mode="x")
    return table[table.chosen].iloc[0]


def check_causal(y, func):
    x = y[:48].copy()
    a = func(x)
    x[np.triu_indices(48)] = 1.0e3
    b = func(x)
    np.testing.assert_array_equal(a[np.tril_indices(48)], b[np.tril_indices(48)])


def table_for(domain, m, out, label, unit):
    rows = []
    # Paired percentage-point differences. Pair at case level before the
    # block weights, with equal series weight on every reported panel.
    for ref, methods in [
        ("all_blocks", list(out)),
        ("open_policy", ["conditioned_policy"]),
        ("conditioned_policy", ["oracle"]),
        ("marginal_state", ["marginal_conditioned"]),
        ("rolling", ["conditioned_policy", "open_policy", "marginal_conditioned"]),
        ("update_paths", ["conditioned_policy", "open_policy", "marginal_conditioned"]),
        ("path_recede", ["conditioned_policy", "open_policy", "marginal_conditioned"]),
        ("fixed_plan", ["conditioned_policy", "open_policy"]),
        ("lag_threshold", ["conditioned_policy", "rolling"]),
        ("marginal_conditioned", ["conditioned_policy"]),
    ]:
        if ref not in out:
            continue
        data = {"history": {"reduction": out[ref]}}
        for name in methods:
            if name in out and name != ref:
                data[name] = {"reduction": out[name]}
        if len(data) < 2:
            continue
        result = summarize(m, data).query('method!="history"').copy()
        result["ref"] = ref
        result["ref_mean"] = result["mean"] - result["diff"]
        result["domain"], result["sample"], result["unit"] = domain, label, unit
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def evaluate(domain):
    start = time.monotonic()
    _, vf, rf, tf = inputs(domain)

    def selected(name):
        d = pd.read_csv(HERE / f"{name}_validation_{domain}.csv")
        return d[d.chosen]

    policies = selected("policy")
    learned = selected("learn")
    controls = selected("controls")
    roll = tune_rolling(domain, vf())
    print(domain, "selected continuous control", roll.to_dict(), flush=True)
    refit = rf()
    test = tf()
    m, p, y = test
    outcomes = {"oracle": threshold(y, 0.2)}
    centre = p.mean(1) if roll.stat == "mean" else np.median(p, axis=1)
    check_causal(y, lambda z: rolling(centre[:48], z, roll.alpha, roll.rho))
    outcomes["rolling"] = performance(y, rolling(centre, y, roll.alpha, roll.rho))
    block, short, best, _ = select(p, y).T
    outcomes.update(all_blocks=block, short_menu=short, block_oracle=best)
    print(
        domain,
        "block / rolling / hindsight",
        *[round(equal(m, outcomes[k]), 4) for k in ["all_blocks", "rolling", "oracle"]],
        flush=True,
    )
    a, labels, w, b, mu, sd = prepare(refit, test)
    for condition, name in [(True, "conditioned_policy"), (False, "open_policy")]:
        epoch = int(policies[policies.condition == condition].iloc[0].epochs)
        allactions = []
        for seed in SEEDS:
            draws, model = policy_fit(a, labels, w, b, condition, seed, (epoch,))
            causality_check(model, mu, sd, test)
            allactions.append(draws[epoch])
            outcomes[name + "_" + str(seed)] = performance(y, draws[epoch])
            print(
                domain,
                name,
                seed,
                equal(m, outcomes[name + "_" + str(seed)]),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        actions = np.mean(allactions, axis=0)
        outcomes[name] = performance(y, actions)
        print(domain, name, equal(m, outcomes[name]), flush=True)
    del a, labels, w, b, mu, sd
    print(
        domain,
        "paired neural",
        table_for(domain, m, outcomes, "full", "pct_mean")
        .query('method=="conditioned_policy"')[["ref", "mean", "ref_mean", "diff", "low", "high"]]
        .to_string(index=False),
        flush=True,
    )
    _, fixed = forecast_controls(m, p, y, controls)
    outcomes.update(fixed)
    outcomes["lag_threshold"] = forward(y, delayed(p), 1)[0]
    if domain != "redset":
        mode = "archive" if domain == "nhs" else "t2"
        reference = pd.read_csv(BASE / "routes/dispatch" / f"blocks_{domain}.csv")
        old = reference[
            (reference["sample"] == "full")
            & (reference.forecast == mode)
            & (reference.ref == "all_blocks")
        ].set_index("method")
        for k, r in [
            ("lag_threshold", "one_slot_delay"),
            ("block_oracle", "best_block_oracle"),
            ("short_menu", "short_menu"),
            ("oracle", "dispatch_oracle"),
        ]:
            np.testing.assert_allclose(
                equal(m, outcomes[k]), old.loc[r, "mean"], atol=1.0e-9, rtol=0.0
            )
        np.testing.assert_allclose(equal(m, block), old.iloc[0]["ref_mean"], atol=1.0e-9, rtol=0.0)
    for condition, name in [(True, "marginal_conditioned"), (False, "marginal_state")]:
        row = learned[learned.condition == condition].iloc[0]
        model = fit(*refit, condition)

        def execute(z, net=model, cond=condition, cfg=row):
            h = features(m.iloc[: len(z)], p[: len(z)], z, cond)
            return apply(net, h, z, cfg.penalty, cfg.carry)

        check_causal(y, execute)
        outcomes[name] = performance(y, execute(y))
        print(
            domain, name, equal(m, outcomes[name]), round(time.monotonic() - start, 1), flush=True
        )
    for name, val in outcomes.items():
        assert val.min() >= -1e-8 and np.all(val <= outcomes["oracle"] + 1e-8), name
    tables = [table_for(domain, m, outcomes, "full", "pct_mean")]
    if domain == "nhs":
        mask = m.acute.to_numpy()
        tables.append(
            table_for(
                domain, m.loc[mask], {k: v[mask] for k, v in outcomes.items()}, "acute", "pct_mean"
            )
        )
    out = pd.concat(tables, ignore_index=True)
    out["training_cases"] = len(refit[0])
    out.to_csv(HERE / f"results_{domain}.csv", mode="x", index=False)
    print(
        domain,
        out.query('method=="conditioned_policy"')[
            ["sample", "ref", "mean", "ref_mean", "diff", "low", "high"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    evaluate(sys.argv[1])
