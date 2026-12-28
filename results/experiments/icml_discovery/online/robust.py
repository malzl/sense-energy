"""Partial reservation and control comparisons with uncertain delivery."""

import sys

from alternatives import cmds, load
from controls import BASE, HERE, B, equal, njit, np, pd, performance
from derating import EXPECTED, MINIMUM, score
from evaluate import check_causal, rolling
from extra_portugal import panel
from hybrid import split
from success_controls import TARGETS, hit, operate
from success_test import selected

# isort: split
from score import summarize


def summaries(m, y, cmd, g):
    performance(y, cmd)
    z = score(y, cmd)
    return equal(m, z[0]), equal(m, z[TARGETS.index(g) + 1])


def quota(g):
    k = int(np.floor(100 * B * MINIMUM / g + 1.0e-10))
    return k, B / k


def rank(y, profiles, r, dose):
    return operate(profiles[r.stat] / EXPECTED, y / EXPECTED, r.alpha, r.rho, dose, 0.0, 0.0)


def reserve(y, profiles, r, c, dose, count, retention=EXPECTED):
    return split(
        y / retention,
        profiles[r.stat] / retention,
        r.alpha,
        r.rho,
        profiles[c.stat] / retention,
        c.alpha,
        c.rho,
        dose,
        count,
    )


def central(y, profiles, c):
    return rolling(profiles[c.stat] / EXPECTED, y / EXPECTED, c.alpha, c.rho)


def tuned(y, profiles, c):
    grid = c[["cap", "scale", "redistribute"]].to_numpy(dtype=float)
    return cmds(y / EXPECTED, profiles[c.stat] / EXPECTED, c.alpha, c.rho, grid)


def validate(domain):
    assert domain in ("nhs", "electricity")
    m, p, y, _, _, _ = load(domain, False)
    settings = pd.read_csv(HERE / f"rolling_validation_{domain}.csv")
    old = selected("hybrid", domain).set_index("target")
    controls = []
    for i, c in settings.iterrows():
        a = central(y, p, c)
        means, _ = summaries(m, y, a, 2)
        row = dict(profile=i, stat=c.stat, alpha=c.alpha, rho=c.rho, mean=means)
        for g in TARGETS:
            k, dose = quota(g)
            f = rank(y, p, c, dose)
            row[f"hit_{g}"] = summaries(m, y, f, g)[1]
        controls.append(row)
    table = pd.DataFrame(controls)
    c = table.loc[table["mean"].idxmax()]
    base = central(y, p, c)
    table["chosen_mean"] = table.index == c.profile
    policy = []
    for g in TARGETS:
        weight = old.loc[g, "weight"]
        k, dose = quota(g)
        r = table.loc[table[f"hit_{g}"].idxmax()]
        table[f"chosen_{g}"] = table.index == r.profile
        top = rank(y, p, r, dose)
        for h in range(k + 1):
            cmd = reserve(y, p, r, c, dose, h)
            if h in (0, k):
                np.testing.assert_allclose(cmd, base if h == 0 else top, atol=1.0e-10, rtol=0.0)
            mean, rate = summaries(m, y, cmd, g)
            policy.append(
                dict(
                    target=g,
                    method="reserve",
                    fraction=h / k,
                    periods=h,
                    max_periods=k,
                    command=dose,
                    weight=weight,
                    reduction=mean,
                    hit=rate,
                    utility=mean + weight * rate,
                )
            )
        for fraction in np.linspace(0, 1, 101):
            cmd = fraction * top + (1 - fraction) * base
            mean, rate = summaries(m, y, cmd, g)
            policy.append(
                dict(
                    target=g,
                    method="blend",
                    fraction=fraction,
                    periods=-1,
                    max_periods=k,
                    command=dose,
                    weight=weight,
                    reduction=mean,
                    hit=rate,
                    utility=mean + weight * rate,
                )
            )
        print(domain, g, "validated", k, flush=True)
    table.to_csv(HERE / f"derating_profiles_{domain}.csv", index=False, mode="x")
    grid = pd.DataFrame(policy)
    grid["chosen"] = False
    grid.loc[grid.groupby(["target", "method"]).utility.idxmax(), "chosen"] = True
    grid.to_csv(HERE / f"derating_policy_{domain}.csv", index=False, mode="x")
    print(domain, grid[grid.chosen].round(4).to_string(index=False), flush=True)


def extra():
    meta, forecasts, truth = [], [], []
    for m, y, _, p, _, _ in panel(early=False):
        meta.append(m)
        forecasts.append((p.mean(1), np.median(p, axis=1)))
        truth.append(y)
    p = {k: np.concatenate([z[i] for z in forecasts]) for i, k in enumerate(("mean", "median"))}
    return pd.concat(meta, ignore_index=True), p, np.concatenate(truth)


def countries():
    root = BASE / "local" / "fev_entsoe_15T" / "test"
    m = pd.read_csv(root / "index.csv")
    y, p = [np.load(root / (key + ".npy")) for key in ["y", "daily"]]
    assert p.shape == (120, 28, 96) and y.shape == (120, 96)
    y = y.reshape(len(m), 48, 2).mean(-1)
    p = p.reshape(len(m), 28, 48, 2).mean(-1)
    return m, {"mean": p.mean(1), "median": np.median(p, axis=1)}, y


@njit
def survivor(y, a, g):
    n, t = y.shape
    out = np.full(n, 100.0)
    for j in range(n):
        peak = y[j].max()
        if peak < g - 1e-13:
            out[j] = 0.0
            continue
        for i in range(t):
            need = g - (peak - y[j, i])
            if need > 1e-13:
                if a[j, i] <= 0.0:
                    out[j] = 0.0
                    break
                out[j] *= max(0.0, min(1.0, (1.0 - need / a[j, i]) / (1.0 - MINIMUM)))
    return out


def evaluate(domain):
    assert domain in ("nhs", "electricity", "additional", "entsoe")
    training = "nhs" if domain == "nhs" else "electricity"
    if domain == "additional":
        m, p, y = extra()
    elif domain == "entsoe":
        m, p, y = countries()
    else:
        m, p, y, _, _, _ = load(domain, True)
    y = np.ascontiguousarray(y)
    table = pd.read_csv(HERE / f"derating_profiles_{training}.csv")
    grid = pd.read_csv(HERE / f"derating_policy_{training}.csv")
    continuous = pd.read_csv(HERE / f"derating_continuous_{training}.csv")
    original = selected("hybrid", training).set_index("target")
    old_rank = selected("success_control", training).set_index("target")
    old_roll = selected("rolling", training).iloc[0]
    c = table[table.chosen_mean].iloc[0]
    masks = {"full": np.ones(len(m), bool)}
    if domain == "nhs":
        masks["acute"] = m.acute.to_numpy()
    results = []
    details = []
    for g in TARGETS:
        r = table[table[f"chosen_{g}"]].iloc[0]
        u = continuous[continuous[f"selected_{g}"]].iloc[0]
        policies = grid[grid.target == g]
        h = policies[(policies.method == "reserve") & policies.chosen].iloc[0]
        rates = policies[policies.method == "reserve"].hit.to_numpy()
        probability = np.clip((h.hit - rates[0]) / (rates[-1] - rates[0]), 0.0, 1.0)
        frac = policies[(policies.method == "blend") & policies.chosen].iloc[0].fraction
        k, dose = quota(g)
        old = original.loc[g]
        ancient = old_rank.loc[g]
        assert abs(h.weight - old.weight) < 1e-10

        def plans(z, r=r, h=h, old=old, g=g, dose=dose, ancient=ancient, frac=frac, u=u):
            q = {key: v[: len(z)] for key, v in p.items()}
            top = rank(z, q, r, dose)
            usual = central(z, q, c)
            return dict(
                robust=reserve(z, q, r, c, dose, int(h.periods)),
                original=reserve(z, q, ancient, old_roll, g / 100.0, int(old.periods), 1.0),
                rolling=usual,
                rank=top,
                blend=(1.0 - frac) * usual + frac * top,
                continuous=tuned(z, q, u),
            )

        for name in plans(y[:48]):
            check_causal(y, lambda z, name=name, plans=plans: plans(z)[name])
        actions = plans(y)
        outcomes = {}
        for name, cmd in actions.items():
            raw = performance(y, cmd)
            scores = score(y, cmd)
            reduction = scores[0]
            rate = scores[TARGETS.index(g) + 1]
            np.testing.assert_allclose(rate, survivor(y, cmd, g / 100), atol=1.0e-7, rtol=0.0)
            assert (reduction <= raw + 1.0e-8).all()
            assert (reduction >= performance(y, MINIMUM * cmd) - 1.0e-8).all()
            outcomes[name] = dict(
                reduction=reduction, hit=rate, utility=reduction + h.weight * rate
            )
            for margin in (0.01, 0.25, 0.5):
                above = survivor(y, cmd, (g + margin) / 100.0)
                below = survivor(y, cmd, (g - margin) / 100.0)
                for sample, mask in masks.items():

                    def avg(a, mask=mask):
                        return equal(m[mask], a[mask])

                    details.append(
                        dict(
                            domain=domain,
                            sample=sample,
                            target=g,
                            method=name,
                            margin=margin,
                            periods=int(h.periods),
                            max_periods=k,
                            weight=h.weight,
                            mixture_probability=probability,
                            deterministic_mean=avg(raw),
                            deterministic_hit=avg(hit(raw, g)),
                            deterministic_near=avg(100.0 * (np.abs(raw - g) <= margin + 1.0e-8)),
                            reduction=avg(reduction),
                            hit=avg(rate),
                            near=avg(below - above),
                            above=avg(above),
                            below=avg(below),
                        )
                    )
        outcomes["mixture"] = {
            key: (1.0 - probability) * outcomes["rolling"][key]
            + probability * outcomes["rank"][key]
            for key in outcomes["rolling"]
        }
        for sample, mask in masks.items():
            for name in outcomes:
                if name == "robust":
                    continue
                pair = {
                    k: {metric: vals[mask] for metric, vals in outcomes[v].items()}
                    for k, v in [("history", name), ("robust", "robust")]
                }
                tab = summarize(m[mask], pair).query('method=="robust"').copy()
                tab["ref"] = name
                tab["ref_mean"] = tab["mean"] - tab["diff"]
                tab["domain"], tab["sample"], tab["target"] = domain, sample, g
                tab["weight"], tab["periods"], tab["max_periods"] = h.weight, int(h.periods), k
                results.append(tab)
        print(domain, g, "scored", flush=True)
    res = pd.concat(results, ignore_index=True)
    res.to_csv(HERE / f"derating_test_{domain}.csv", mode="x", index=False)
    pd.DataFrame(details).to_csv(HERE / f"derating_margins_{domain}.csv", mode="x", index=False)
    print(
        domain,
        res.query('metric=="utility" and sample=="full"')[
            ["target", "ref", "mean", "ref_mean", "diff", "low", "high"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    {"validation": validate, "test": evaluate}[sys.argv[2]](sys.argv[1])
