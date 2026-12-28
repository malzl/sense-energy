"""What does one group of hospitals teach about the others? LightGBM with all five weather variables, same features and settings.

Every model is tested only on sites of trusts that it has not seen, and every model gets the same number of training rows.
  group      trained on acute, on other inpatient, on other clinical, or on all sites; five folds of trusts
  random11, random26   random sites in the number of the two smaller groups (five draws), because fewer sites could be the reason for a larger error
  shape15    for each site: the 15 sites of other trusts with the most similar weekly profile (estimation period)
  eric15     the 15 sites of other trusts with the most similar ERIC data (type, area, age, energy, backlog, water, tenure)
  far15      the 15 least similar weekly profiles; near15: the 15 nearest sites; random15: random sites of other trusts (five draws)
Measures: CRPS over all seven days, every third issue of the test period; change of the median on the hottest 5% of days of summer 2026
and on the coldest 5% of winter 2010-11.

    python group_transfer.py          writes private/group_transfer.npz (sites) and group_transfer.csv (aggregates)
"""

import os

import numpy as np
import pandas as pd
from response import frame, windows
from rich_results import interval, weights
from run_rich import chosen, weather
from scenario_base import GROUPS, HOME, HOURS, PRIVATE, panel

ROWS, CHECK, DRAWS = 150000, 100000, 5
SETS = {"train": 1600000, "valid": 900000}
EVENTS = {"s2026": ("3s", (6, 7, 8), 0.95), "w2010": ("3w", (12, 1, 2), 0.05)}
D = {}


def folds(trust, service, n=5):
    """Trusts in folds with about the same number of sites of each group."""
    code, names = pd.factorize(trust)
    count = np.array(
        [[((code == k) & (service == g)).sum() for g in range(3)] for k in range(len(names))], float
    )
    load, fold = np.zeros((n, 3)), np.empty(len(names), int)
    for k in np.argsort(-(count / count.sum(0)).max(1)):
        cost = [
            (((load + (np.arange(n) == i)[:, None] * count[k]) / count.sum(0)).max(0)).sum()
            + 1e-3 * load[i].sum()
            for i in range(n)
        ]
        fold[k] = int(np.argmin(cost))
        load[fold[k]] += count[k]
    print("sites by fold and group\n", load.astype(int))
    return fold[code]


def nearest(X, trust, n, far=False):
    d = ((X[:, None] - X[None]) ** 2).mean(-1)
    d[trust[:, None] == trust[None]] = -np.inf if far else np.inf
    return np.argsort(-d if far else d, axis=1, kind="stable")[:, :n]


def jobs(a):
    from heterogeneity import score, traits

    service, trust = np.asarray(a["service"]), pd.factorize(a["trust"])[0]
    fold, rng, out = folds(trust, service), np.random.default_rng(20261228), []
    for k in range(5):
        free, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        for g, name in enumerate(("acute", "inpatient", "clinical")):
            out.append((name, 0, free[service[free] == g], test))
        out.append(("all", 0, free, test))
        for n in (11, 26):
            for r in range(DRAWS):
                # The groups also lose their sites in the fold, so the random sets keep the same share.
                out.append(
                    (
                        f"random{n}",
                        r,
                        rng.choice(free, round(n * len(free) / 77), replace=False),
                        test,
                    )
                )
    s = a["split"]
    y = a["y"][s[0] : s[1]] / a["scale"]
    week = (a["weekday"].astype(int) * 48 + a["slot"])[s[0] : s[1]]
    shape = np.stack(
        [np.nanmean(np.where((week == i)[:, None], y, np.nan), 0) for i in range(336)], 1
    )
    _, f, g, chp = traits(a)
    names = [
        k
        for k in f
        if k
        not in (
            "latitude",
            "northern England",
            "London",
            "rural",
            "weekend demand",
            "night demand",
            "mean demand",
        )
    ]
    eric = np.column_stack(
        [
            np.nan_to_num(
                f[k].astype(float) * 2
                if set(np.unique(f[k][np.isfinite(f[k])])) <= {0.0, 1.0}
                else score(f[k])
            )
            for k in names
        ]
    )
    place = a["coords"] * [1, np.cos(np.radians(52.5))]
    picks = {
        "shape15": nearest(shape, trust, 15),
        "eric15": nearest(eric, trust, 15),
        "far15": nearest(shape, trust, 15, True),
        "near15": nearest(place, trust, 15),
    }
    for name, p in picks.items():
        out += [(name, 0, p[j], np.array([j])) for j in range(77)]
    for r in range(DRAWS):
        out += [
            (
                "random15",
                r,
                rng.choice(np.flatnonzero(trust != trust[j]), 15, replace=False),
                np.array([j]),
            )
            for j in range(77)
        ]
    return out


def work(job):
    """One fit; median path for the test sites on all issues, and the pooled error quantiles."""
    from grid import P
    from models import F, calibrate, learner

    _, _, train, test = job
    pick = {}
    for part, n in (("train", ROWS), ("valid", CHECK)):
        pick[part] = np.flatnonzero(np.isin(D[part]["j"], train))[:n]
        assert len(pick[part]) > 0.6 * n, (job[0], len(train), len(pick[part]))
    k = pick["train"]
    m = learner("rich", D["train"]["x"][k], D["train"]["y"][k], None)
    k = pick["valid"]
    v = tuple(D["valid"][c][k] for c in "ujt")
    q = calibrate(v, D["valid"]["y"][k] - m.predict(D["valid"]["x"][k], num_threads=1), 1, False)[0]
    out = {
        s: np.stack(
            [
                m.predict(D[s][:, j].reshape(-1, D[s].shape[-1]), num_threads=1).reshape(-1, HOURS)
                for j in test
            ],
            1,
        ).astype("f")
        for s in ("issued", *EVENTS)
    }
    assert q.shape == (len(F) - 1, len(P))
    return out, q.astype("f")


def crps(i):
    from cadence_scores import score_fresh
    from grid import P
    from models import F

    a, b = D["a"], D["issues"][i]
    band = np.searchsorted(F, np.arange(HOURS), side="right") - 1
    ratio = (a["week"][b] / a["scale"])[:, None, None]
    out = np.empty((len(D["point"]), 77, 7), "f")
    for s in range(len(D["point"])):
        q = np.maximum((D["point"][s][i][:, :, None] + D["error"][s][:, band]) * ratio, 0)
        z = np.concatenate([q, q[:, -1:].repeat(384 - HOURS, axis=1)], axis=1).astype("f")
        c = score_fresh(a, int(b), z, np.asarray(P, float))["crps"][:, :HOURS].reshape(77, 7, 48)
        n = np.isfinite(c).sum(-1)
        out[s] = 100 * np.where(n > 0, np.nansum(c, -1) / np.maximum(n, 1), np.nan)
    return out


def main():
    os.umask(0o077)
    from fitted_nodes import rich_design
    from models import dataset, features, sample

    a0 = panel()
    plan = jobs(a0)
    rich_design()
    a = dataset(long=True)
    np.testing.assert_array_equal(a["anchors"], a0["anchors"])
    tr, te, val, ve = a["split"][:4]
    for part, first, last, seed in (("train", tr, te, 1), ("valid", val, ve, 2)):
        u, j, t = sample(a, first, last, SETS[part], seed)
        o = np.random.default_rng(seed).permutation(
            len(u)
        )  # the first quarter of a sample has short lead times only
        u, j, t = u[o], j[o], t[o]
        D[part] = dict(
            u=u, j=j, t=t, y=a["y"][t, j] / a["week"][u, j], x=features(a, u, j, t, "rich", 0)
        )
    w, ifs = dict(a["w"]), dict(a["ifs"])

    def table(issues, W):
        a["w"], a["ifs"] = dict(w, temp=W["temp"]), dict(ifs, **W)
        u, j, t = np.indices((len(issues), 77, HOURS)).reshape(3, -1)
        u = issues[u]
        x = features(a, u, j, np.minimum(u + t, a["split"][-1] - 1), "rich", 0)
        a["w"], a["ifs"] = w, ifs
        return x.reshape(len(issues), 77, HOURS, -1)

    issues = np.asarray(a["anchors"][::3])
    D["issues"], D["issued"] = issues, table(issues, weather("issued"))
    base = {}
    for name, (every, _, _) in EVENTS.items():
        base[name] = chosen(a0, every)
        D[name] = table(base[name], weather(name))
    print("rows", {k: len(D[k]["j"]) for k in SETS}, "fits", len(plan), flush=True)
    import multiprocessing as mp

    with mp.get_context("fork").Pool(16) as pool:
        done = pool.map(work, plan, chunksize=4)
    keys = list(dict.fromkeys((p[0], p[1]) for p in plan))
    n = len(keys)
    D["point"] = np.full((n, len(issues), 77, HOURS), np.nan, "f")
    D["error"] = np.full((n, 77, *done[0][1].shape), np.nan, "f")
    event = {e: np.full((n, len(base[e]), 77, 7), np.nan) for e in EVENTS}
    for (name, r, _, test), (out, q) in zip(plan, done, strict=False):
        s = keys.index((name, r))
        D["point"][s][:, test], D["error"][s][test] = out["issued"], q
        for e in EVENTS:
            both = np.isin(base[e], issues)
            now = out[e][both].reshape(both.sum(), len(test), 7, 48)
            was = out["issued"][np.searchsorted(issues, base[e][both])].reshape(now.shape)
            level = (a["week"][base[e][both]] / a["scale"])[:, test, None]
            event[e][s][np.ix_(np.flatnonzero(both), test)] = (
                100 * (np.maximum(now, 0) - np.maximum(was, 0)).mean(-1) * level
            )
    assert np.isfinite(D["point"]).all() and np.isfinite(D["error"]).all()
    D["a"] = a
    with mp.get_context("fork").Pool(16) as pool:
        score = np.stack(
            pool.map(crps, range(len(issues)), chunksize=4), 1
        )  # [set, issue, site, lead]
    np.savez(
        PRIVATE / "group_transfer.npz",
        keys=np.array([f"{k}|{r}" for k, r in keys]),
        crps=score,
        issues=issues,
        **{f"{e}_change": v for e, v in event.items()},
        **{f"{e}_issues": base[e] for e in EVENTS},
    )

    f, service, draws = frame(a0), np.asarray(a0["service"]), weights()
    at, rows = np.searchsorted(a0["anchors"], issues), []
    block = f["block"][at]
    names = list(dict.fromkeys(k for k, _ in keys))
    mean = {k: np.nanmean(score[[i for i, q in enumerate(keys) if q[0] == k]], 0) for k in names}
    ok = np.all([np.isfinite(v) for v in mean.values()], 0)
    for k, v in mean.items():
        for g in (-1, 0, 1, 2):
            keep = ok & ((service == g) | (g < 0))[None, :, None]
            for what, x in (
                ("crps", v),
                ("against all", v - mean["all"]),
                ("against random15", v - mean["random15"]),
            ):
                rows.append(
                    (what, k, "All sites" if g < 0 else GROUPS[g], *interval(x, keep, block, draws))
                )
    for e, (_, months, p) in EVENTS.items():
        i = np.searchsorted(a0["anchors"], base[e])
        T = np.where(
            np.isin(f["month"][i], months),
            windows(dict(a0, anchors=base[e]), weather(e)["temp"]),
            np.nan,
        )
        cut = np.nanquantile(T.transpose(1, 0, 2).reshape(77, -1), p, axis=1)[None, :, None]
        hit = cut < T if p > 0.5 else cut > T
        for k in names:
            v = np.nanmean(event[e][[i for i, q in enumerate(keys) if q[0] == k]], 0)
            for g in (-1, 0, 1, 2):
                keep = hit & np.isfinite(v) & ((service == g) | (g < 0))[None, :, None]
                rows.append(
                    (
                        e,
                        k,
                        "All sites" if g < 0 else GROUPS[g],
                        *interval(v, keep, f["block"][i], draws),
                    )
                )
    t = pd.DataFrame(rows, columns=["what", "trained", "group", "value", "lo", "hi"])
    t.to_csv(HOME / "group_transfer.csv", index=False)
    t["v"] = [
        f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in zip(t.value, t.lo, t.hi, strict=False)
    ]
    pd.set_option("display.width", 220)
    print(
        t.pivot(index=["what", "trained"], columns="group", values="v")
        .reindex(names, level=1)
        .to_string()
    )


if __name__ == "__main__":
    main()
