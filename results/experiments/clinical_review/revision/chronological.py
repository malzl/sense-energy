"""Finite daily store. Replenish after observing the entire withdrawal, never before."""

import numpy as np
from decisions import SEASON_ID, TREE, TYPE, best, dot, meta, paired, summarize
from heat import inputs, profile
from study import acute, cohorts, masks, native13, paths, readmodel, w, write


def sequential(x, h, cop, rate):
    """Four hours ending by 20:00. Start with one hour at the historical heat peak.
    Additional charge or discharge capacity = one quarter of that peak.
    """
    assert x.shape == h.shape == cop.shape
    shift = np.minimum(rate, np.minimum(h, 0.1 * x * cop))
    assert np.all((shift >= 0) & (h / cop <= x + 1e-8))
    peak = x.max(1)
    result = []
    for i in range(33):
        stop = i + 8
        delta = shift[:, i:stop]
        energy = delta.sum(1) / 2
        # The deficit is known at stop. The charge rate stays fixed until midnight.
        recharge = energy * 2 / (48 - stop)
        assert np.all(energy <= 4 * rate + 1e-7) and np.all(recharge <= rate + 1e-7)
        before = x[:, :i].max(1, initial=0)
        inside = (x[:, i:stop] - delta / cop[:, i:stop]).max(1)
        after = (x[:, stop:] + recharge[:, None] / cop[:, stop:]).max(1)
        result.append(peak - np.maximum(np.maximum(before, inside), after))
    return np.column_stack(result)


def verify():
    rng = np.random.default_rng(413)
    for i in (0, 7, 16, 24, 32):
        h = rng.uniform(0, 800, 48)
        cop = rng.uniform(1.7, 4.2, 48)
        x = 400 + rng.uniform(0, 1200, 48) + h / cop
        rate = 100
        soc = 4 * rate
        timeline = []
        for t in range(48):
            if t == i + 8:
                recharge = 2 * (4 * rate - soc) / (48 - t)
            if t < i:
                move = 0
            elif t < i + 8:
                move = -min(h[t], 0.1 * x[t] * cop[t], rate)
            else:
                move = recharge
            assert -rate <= move <= rate
            soc += move / 2
            assert -1e-8 <= soc <= 4 * rate + 1e-8
            timeline.append(x[t] + move / cop[t])
        np.testing.assert_allclose(soc, 4 * rate)
        np.testing.assert_allclose(
            x.max() - max(timeline),
            sequential(x[None], h[None], cop[None], rate)[0, i],
            atol=1.0e-9,
        )


def run():
    verify()
    sites, e, fy, t, tc = inputs()
    _, test, all_days = w.panel()
    s = all_days[all_days.j.isin(acute)]
    sub = s[s.j.isin(sites)]
    site = sub.j.to_numpy()
    day = sub.d.to_numpy()
    x0 = 2 * w.y[day, site]
    draws = {
        "Chronos": 2 * paths(test, sub, native13(test, s))[0],
        TREE: 2 * paths(test, sub, readmodel(w.MODELS[TREE]))[0],
    }
    code = SEASON_ID * 3 + TYPE
    groups = masks(sub, False, {"all": np.ones(len(day), bool)})
    rows = []
    comparisons = []
    for scenario, args in [
        ("joint", {}),
        ("boiler only", {"retire": False}),
        ("joint gas shape", {"gas_shape": True}),
    ]:
        n = len(day)
        scores = {
            k: np.full((n, 33), np.nan)
            for k in [
                "fixed",
                "season",
                "analogue",
                "Chronos",
                TREE,
                "Chronos issued",
                "peak probability",
                "hindsight",
            ]
        }
        pk = np.zeros(n)
        high = np.zeros(n, bool)
        for j in sites:
            sel = site == j
            days = day[sel]
            (lost, h, cop), _, convert = profile(e.loc[j], fy, t[j], tc[:, j], **args)
            rate = 0.25 * h[fy].max()
            assert rate > 0
            adj = 2 * w.y[:, j] + lost + h / cop
            np.testing.assert_allclose(adj[days], x0[sel] + lost[days] + h[days] / cop[days])
            pk[sel] = adj[days].max(1)
            scores["hindsight"][sel] = sequential(adj[days], h[days], cop[days], rate)
            prior = w.valid[:, j] & (w.date < "2025-06")
            high[sel] = pk[sel] > np.quantile(adj[prior].max(1), 0.9)
            previous = sequential(adj[prior], h[prior], cop[prior], rate)
            scores["fixed"][sel] = previous.mean(0)
            for k in np.unique(code[days]):
                scores["season"][sel & (code[day] == k)] = previous[code[prior] == k].mean(0)
            # Same 28 weather paths and comparable days as in heat.py.
            library = fy & ~w.clock
            history = tc[library, j]
            now = tc[days, j]
            closest = (((now[:, None] - history[None]) ** 2).mean(-1)).argsort(1, kind="stable")[
                :, :28
            ]
            order = np.random.default_rng(413 + int(j)).random(closest.shape).argsort(1)
            offset = (t[j][library] - history)[np.take_along_axis(closest, order, axis=1)]
            a, b, c = convert((now[:, None] + offset).reshape(-1, 48))
            recent = []
            for d in days:
                prev = np.flatnonzero(w.valid[: d - 1, j] & (TYPE[: d - 1] == TYPE[d]))[-28:]
                assert len(prev) == 28 and prev.max() <= d - 2
                recent.append(2 * w.y[prev, j])
            for rule, load in [
                ("analogue", np.array(recent)),
                *[(k, v[sel].transpose(0, 2, 1)) for k, v in draws.items()],
            ]:
                net = load.reshape(-1, 48)
                y = net + a + b / c
                scores[rule][sel] = sequential(y, b, c, rate).reshape(len(days), 28, 33).mean(1)
                if rule == "Chronos":
                    f, g, lift = convert(np.repeat(now, 28, axis=0))
                    scores["Chronos issued"][sel] = (
                        sequential(net + f + g / lift, g, lift, rate)
                        .reshape(len(days), 28, 33)
                        .mean(1)
                    )
                    scores["peak probability"][sel] = (
                        w.mass(w.timing(y), 4)[:, :33].reshape(len(days), 28, 33).mean(1)
                    )
        outcomes = {}
        for rule, p in scores.items():
            assert np.isfinite(p).all()
            active = best(p)
            for skip in [False, True] if rule != "peak probability" else [False]:
                prob = active * (p.max(1, keepdims=True) > 1e-8) if skip else active
                reduced = dot(prob, scores["hindsight"])
                outcomes[rule + (" optional" if skip else "")] = np.column_stack(
                    [
                        100 * reduced / pk,
                        reduced,
                        100 * dot(prob, scores["hindsight"] < -1e-7),
                        100 * prob.sum(1),
                    ]
                )
        for group, incl in cohorts(site).items():
            if group not in ("acute", "generating", "no unit"):
                continue
            for sample, mask in {**groups, "high peak": high}.items():
                take = incl & mask
                if not take.any():
                    continue
                head = dict(scenario=scenario, group=group, sample=sample, **meta(sub, take))
                for rule, vals in outcomes.items():
                    pct, kw, worse, acted = summarize(sub, take, vals)
                    rows.append(
                        dict(
                            **head, rule=rule, reduction=pct, saved_kw=kw, worse=worse, acted=acted
                        )
                    )
                    if group == "acute" and rule not in (
                        "Chronos",
                        "hindsight",
                        "hindsight optional",
                    ):
                        diff = paired(sub, take, outcomes["Chronos"] - vals)
                        comparisons.append(dict(**head, reference=rule, **diff.iloc[0].to_dict()))
        print(scenario, len(sub), flush=True)
    write("chronological", rows)
    write("chronological_pairs", comparisons)


if __name__ == "__main__":
    run()
