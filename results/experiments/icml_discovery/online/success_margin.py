"""Sensitivity of the rank rule to an illustrative 5% delivery shortfall.

The budget applies to commanded power in every simulation. The reserve
variant spends g/0.95 when it selects a period, so fewer periods qualify.
The operator never sees future demand or unobserved shortfall.
"""

import sys

from controls import HERE, inputs, np, pd, performance
from evaluate import check_causal, rolling
from success_controls import TARGETS, hit, operate
from success_test import selected

# isort: split
from score import summarize

DELIVERY = 0.95


def act(profile, y, g, cfg):
    assert cfg.scale == 0.0 and cfg.extra == 0.0

    def go(t):
        return operate(profile[: len(t)], t, cfg.alpha, cfg.rho, g / 100.0, 0.0, 0.0)

    check_causal(y, go)
    cmd = go(y)
    np.testing.assert_array_equal((cmd > 1e-10).sum(1), np.full(len(y), int(80 / g + 1e-8)))
    return cmd


def test(domain):
    _, _, _, data = inputs(domain)
    m, p, y = data()
    profile = {"mean": p.mean(1), "median": np.median(p, axis=1)}
    control = selected("success_control", domain)
    candidates = pd.read_csv(HERE / f"success_control_validation_{domain}.csv").query(
        "alpha==0 and scale==0"
    )
    static = candidates.loc[candidates.groupby("target").success.idxmax()]
    old = selected("rolling", domain).iloc[0]
    roll = rolling(profile[old.stat], y, old.alpha, old.rho)
    results = []
    for g in TARGETS:
        cfg = control[control.target == g].iloc[0]
        open_cfg = static[static.target == g].iloc[0]
        for reserve in [False, True]:
            goal = g / DELIVERY if reserve else g
            plans = dict(
                rank=act(profile[cfg.stat], y, goal, cfg),
                fixed=act(profile[open_cfg.stat], y, goal, open_cfg),
                rolling=roll,
            )
            for cmd in plans.values():
                performance(y, cmd)
            for delivery in [1.0, DELIVERY]:
                score = {k: performance(y, delivery * cmd) for k, cmd in plans.items()}
                if not reserve and delivery < 1.0:
                    assert hit(score["rank"], g).max() == 0.0
                panels = {"full": np.ones(len(m), bool)}
                if domain == "nhs":
                    panels["acute"] = m.acute.to_numpy()
                for sample, mask in panels.items():
                    for ref in ["fixed", "rolling"]:
                        pair = {
                            k: dict(hit=hit(score[method][mask], g), reduction=score[method][mask])
                            for k, method in [("history", ref), ("rank", "rank")]
                        }
                        tab = summarize(m[mask], pair).query('method=="rank"').copy()
                        tab["ref"] = ref
                        tab["ref_mean"] = tab["mean"] - tab["diff"]
                        tab["domain"], tab["sample"], tab["target"] = domain, sample, g
                        tab["reserve"], tab["delivery"] = reserve, delivery
                        tab["slots"] = int(80 / goal + 1e-8)
                        tab["static_profile"] = open_cfg.stat
                        results.append(tab)
    res = pd.concat(results, ignore_index=True)
    res.to_csv(HERE / f"success_margin_{domain}.csv", mode="x", index=False)
    print(
        domain,
        res.query('reserve and delivery<1 and metric=="hit" and ref=="rolling"')[
            ["sample", "target", "mean", "ref_mean", "diff", "low", "high"]
        ]
        .round(2)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    test(sys.argv[1])
