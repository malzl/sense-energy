"""Chronological final fits for the objective-conditioned policy and matched controls."""

import sys
import time

from controls import HERE, B, equal, inputs, np, pd, performance
from evaluate import check_causal, rolling
from learn import features
from policy import SEEDS, fit, prepare, tensor
from success_controls import GUARD, TARGETS, hit, operate
from success_policy import MODES, fit_family, infer

# isort: split
from online_dispatch import threshold
from score import summarize


def selected(name, domain):
    tab = pd.read_csv(HERE / f"{name}_validation_{domain}.csv")
    return tab[tab.chosen]


def family_causality_check(test, mu, sd, model):
    m, p, y = test
    for i in range(len(MODES)):
        check_causal(
            y,
            lambda z, mode=i: infer(
                model, tensor(features(m.iloc[:48], p[:48], z, True), mu, sd), mode
            ),
        )


def predictions(domain, refit, test):
    start = time.monotonic()
    epoch = int(selected("policy", domain).query("condition").iloc[0].epochs)
    family_epoch = int(selected("success_policy", domain).iloc[0].epochs)
    a, labels, w, b, mu, sd = prepare(refit, test)
    draws = []
    for seed in SEEDS:
        raw, _ = fit(a, labels, w, b, True, seed, (epoch,))
        print(domain, seed, "mean", round(time.monotonic() - start, 1), flush=True)
        model = fit_family(a, labels, w, seed, family_epoch, lambda *_: None)
        family_causality_check(test, mu, sd, model)
        draws.append({"prior": raw[epoch], **{g: infer(model, b, i) for i, g in enumerate(MODES)}})
        print(domain, seed, "family", round(time.monotonic() - start, 1), flush=True)
    return draws


def recap(old, cap):
    # Reuse the causal sequence of fractions of available energy, save
    # energy above the cap and apply the same fractions to the larger tank.
    remaining = np.full(len(old), B)
    prior = np.full(len(old), B)
    new = np.zeros_like(old)
    for i in range(old.shape[1]):
        right = old[:, i]
        share = np.divide(right, prior, out=np.zeros_like(prior), where=prior > 0)
        new[:, i] = np.minimum(cap, np.minimum(remaining, share * remaining))
        prior -= right
        remaining -= new[:, i]
    assert (new >= np.minimum(old, cap) - 1e-10).all()
    return new


def comparisons(m, out, g):
    quantities = {
        k: dict(hit=hit(z, g), lower=hit(z, g - 0.25), upper=hit(z, g + 0.25), reduction=z)
        for k, z in out.items()
    }
    for ref, methods in [
        ("prior", list(out)),
        ("rolling", ["receding", "family", "family_exact"]),
        ("receding", ["family", "family_exact", "prior_exact", "oracle"]),
        ("prior_guard", ["family"]),
        ("prior_exact", ["family_exact"]),
        ("family_mean_guard", ["family"]),
        ("family_mean_exact", ["family_exact"]),
        ("fixed_ranks", ["receding"]),
    ]:
        diff = {"history": quantities[ref], **{k: quantities[k] for k in methods if k != ref}}
        tab = summarize(m, diff).query('method!="history"').copy()
        tab["ref"] = ref
        tab["ref_mean"] = tab["mean"] - tab["diff"]
        yield tab


def run(domain):
    _, _, refit, test = inputs(domain)
    data = test()
    m, p, y = data
    draws = predictions(domain, refit(), data)
    control = selected("success_control", domain)
    avg = {k: np.mean([z[k] for z in draws], axis=0) for k in draws[0]}
    prior = performance(y, avg["prior"])
    previous = pd.read_csv(HERE / f"tails_{domain}.csv").query('sample=="full"')
    np.testing.assert_allclose(
        equal(m, prior), previous.query('method=="learned_1"').iloc[0]["mean"], atol=1e-8, rtol=0.0
    )
    prof = {"mean": p.mean(1), "median": np.median(p, axis=1)}
    old = selected("rolling", domain).iloc[0]
    roll = performance(y, rolling(prof[old.stat], y, old.alpha, old.rho))
    np.testing.assert_allclose(
        equal(m, roll), previous.query('method=="rolling_1"').iloc[0]["mean"], atol=1e-8, rtol=0.0
    )
    oracle = threshold(y, 0.2)
    panels = {"full": np.ones(len(m), bool)}
    if domain == "nhs":
        panels["acute"] = m.acute.to_numpy()
    results = []
    seeds = []
    for g in TARGETS:
        cfg = control[control.target == g].iloc[0]
        profile = prof[cfg.stat]
        cap = g / 100.0

        def apply(z, use_lags, profile=profile, cfg=cfg, cap=cap):
            return operate(
                profile[: len(z)],
                z,
                cfg.alpha if use_lags else 0.0,
                cfg.rho,
                cap,
                cfg.scale,
                cfg.extra,
            )

        for flag in [True, False]:
            check_causal(y, lambda z, lagged=flag: apply(z, lagged))
        out = dict(
            prior=prior,
            rolling=roll,
            oracle=oracle,
            receding=performance(y, apply(y, True)),
            fixed_ranks=performance(y, apply(y, False)),
            joint_mean=performance(y, avg[0]),
            family=performance(y, avg[g]),
            family_exact=performance(y, recap(avg[g], cap)),
        )
        for name, commands in [("prior", avg["prior"]), ("family_mean", avg[0])]:
            for suffix, extra in [("exact", 0.0), ("guard", GUARD)]:
                z = performance(y, recap(commands, cap + extra))
                assert (hit(z, g) >= hit(performance(y, commands), g)).all()
                out[name + "_" + suffix] = z
        assert all((oracle >= z - 1e-7).all() for z in out.values())
        for sample, mask in panels.items():
            mt = m[mask]
            tab = pd.concat(
                comparisons(mt, {k: v[mask] for k, v in out.items()}, g), ignore_index=True
            )
            tab["domain"], tab["sample"], tab["target"] = domain, sample, g
            results.append(tab)
            print(
                domain,
                sample,
                g,
                {k: round(equal(mt, hit(v[mask], g)), 2) for k, v in out.items()},
                flush=True,
            )
            for seed, commands in zip(SEEDS, draws, strict=True):
                for name, cmd in [
                    ("prior", commands["prior"]),
                    ("family", commands[g]),
                    ("joint_mean", commands[0]),
                ]:
                    v = performance(y[mask], cmd[mask])
                    seeds.append(
                        dict(
                            domain=domain,
                            sample=sample,
                            target=g,
                            method=name,
                            seed=seed,
                            success=equal(mt, hit(v, g)),
                            reduction=equal(mt, v),
                        )
                    )
    pd.concat(results, ignore_index=True).to_csv(
        HERE / f"success_test_{domain}.csv", mode="x", index=False
    )
    pd.DataFrame(seeds).to_csv(HERE / f"success_stability_{domain}.csv", mode="x", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
