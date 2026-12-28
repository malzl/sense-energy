"""What do clusters add to the official site type? Trusts left out, clusters learned without any energy variable.

Outcomes: log electricity per m2, log heating fuel per m2, reported overheating and reported electrical failure (yes or
no). Ten folds of trusts, repeated five times; imputation, components, cluster centres and coefficients come from the
other nine folds. Linear or logistic models with a small ridge penalty. Reference: the nine official site types and
floor area. Additions: three clusters; clusters inside the three groups; the leading components as numbers; all variables
in boosted trees. Score: share of the variance (outcomes in logs) or of the deviance (yes or no) explained in
held-out trusts, and its change against the reference, with 95% intervals from resampled trusts. Within a group, the
share refers to the mean of that group. "components, no area ratios" leaves out every variable that is divided by floor
area, because an error in the area would move such variables and the outcome together.
Writes clusters/explained.csv.
"""

import warnings

import numpy as np
import pandas as pd
from existence import components, km, number
from joblib import Parallel, delayed
from matrix import OUT, YEARS, sites, standard
from sklearn.ensemble import HistGradientBoostingClassifier as TreeC
from sklearn.ensemble import HistGradientBoostingRegressor as TreeR
from sklearn.linear_model import LogisticRegression, Ridge

warnings.filterwarnings("ignore")
INSIDE = {0: 3, 1: 4, 2: 3}  # number of clusters inside each group
OUTCOMES = {"electricity": "o_elec", "heat": "o_heat", "overheating": "o_overheating", "electrical failure": "o_electrical"}  # fmt: skip
RATIOS = [  # variables divided by floor area
    "finance cost", "maintenance cost", "severe backlog", "lesser backlog", "backlog investment", "single rooms",
    "isolation rooms", "inpatient meals", "laundry", "porters", "catering staff", "clinical waste", "offensive waste",
    "domestic waste", "food waste", "confidential waste", "water", "cleaning cost", "cleaning staff", "parking spaces",
    "land", "floor area per building",
]  # fmt: skip
MODELS = ["type and area", "three clusters", "clusters inside groups", "components", "components, no area ratios", "all variables, trees", "type only", "three clusters only"]  # fmt: skip
FOLDS, REPEATS, DRAWS = 10, 5, 1999


def dummies(v, levels):
    return np.stack([(v == k).astype(float) for k in levels], 1)


def features(d, X, tr):
    """Design matrices with everything learned on the training sites."""
    Z, _ = standard(X)  # scaling is unsupervised and holds no outcome
    q = number(Z[tr], np.random.default_rng(0), 5)
    P, (m, v) = components(Z[tr], q)
    A = (Z - m) @ v.T
    three = km(P, 3).predict(A)
    inside = np.zeros(len(d), int)
    for g, k in INSIDE.items():
        i = d.group.eq(g).to_numpy()
        Zg, _ = standard(X[i].loc[:, X[i].std() > 0])
        t = tr[i]
        P2, (m2, v2) = components(Zg[t], number(Zg[t], np.random.default_rng(0), 5))
        inside[i] = 10 * g + km(P2, k).predict((Zg - m2) @ v2.T)
    N = Z[:, [c[2:] not in RATIOS and c != "e_floor area" for c in X]]
    P3, (m3, v3) = components(N[tr], number(N[tr], np.random.default_rng(0), 5))
    F = (N - m3) @ v3.T
    kind = dummies(d.type9.to_numpy(), sorted(d.type9.unique()))
    size = ((np.log(d.gia) - np.log(d.gia).mean()) / np.log(d.gia).std()).to_numpy()[:, None]
    base = np.c_[kind, size, size**2]
    return {
        "type only": kind,
        "type and area": base,
        "three clusters only": dummies(three, range(3)),
        "three clusters": np.c_[base, dummies(three, range(3))],
        "clusters inside groups": np.c_[base, dummies(inside, np.unique(inside))],
        "components": np.c_[base, A / A[tr].std(0)],
        "components, no area ratios": np.c_[base, F / F[tr].std(0)],
        "all variables, trees": np.c_[base, X.to_numpy(float)],
    }


def predict(name, D, y, tr, binary, seed):
    if name.endswith("trees"):
        kw = dict(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=8,
            min_samples_leaf=20,
            l2_regularization=5,
            random_state=seed,
        )
        m = (TreeC if binary else TreeR)(**kw).fit(D[tr], y[tr])
    else:
        m = LogisticRegression(C=1.0, max_iter=2000) if binary else Ridge(1.0)
        m.fit(D[tr], y[tr])
    return m.predict_proba(D)[:, 1] if binary else m.predict(D)


def loss(y, p, binary):
    p = np.clip(p, 1e-3, 1 - 1e-3) if binary else p
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)) if binary else (y - p) ** 2


def one(d, X, name, repeat):
    y = d[OUTCOMES[name]].to_numpy(float)
    binary = name in ("overheating", "electrical failure")
    ok = np.isfinite(y)
    d, X = d[ok].reset_index(drop=True), X[ok].reset_index(drop=True)
    y = (y[ok] > 0).astype(float) if binary else np.log(y[ok])
    t = d.trust.unique()
    fold = pd.Series(np.random.default_rng(repeat).permutation(len(t)) % FOLDS, t)[
        d.trust
    ].to_numpy()
    out = {m: np.zeros(len(y)) for m in [*MODELS, "mean", "group mean"]}
    for f in range(FOLDS):
        tr = fold != f
        D = features(d, X, tr)
        for m in MODELS:
            out[m][~tr] = loss(y, predict(m, D[m], y, tr, binary, repeat), binary)[~tr]
        out["mean"][~tr] = loss(y, np.full(len(y), y[tr].mean()), binary)[~tr]
        own = pd.Series(y[tr]).groupby(d.group.to_numpy()[tr]).mean()[d.group].to_numpy()
        out["group mean"][~tr] = loss(y, own, binary)[~tr]
    return pd.DataFrame(out).assign(trust=d.trust, group=d.group)


def summary(L, info):
    rows = []
    rng = np.random.default_rng(0)
    for g, name in ((None, "all"), (0, "acute"), (1, "other inpatient"), (2, "other clinical")):
        s = L if g is None else L[L.group.eq(g)]
        if len(s) < 100:
            continue
        t = s.groupby("trust")[[*MODELS, "mean" if g is None else "group mean"]].sum().to_numpy()
        w = rng.exponential(size=(DRAWS, len(t)))
        a, b = t.sum(0), w @ t
        for i, m in enumerate(MODELS):
            v, vb = 100 * (1 - a[i] / a[-1]), 100 * (1 - b[:, i] / b[:, -1])
            r, rb = 100 * (1 - a[0] / a[-1]), 100 * (1 - b[:, 0] / b[:, -1])
            rows.append(
                info
                | dict(sites_in=name, sites=len(s), trusts=len(t), model=m, explained=v)
                | dict(zip(("lo95", "hi95"), np.quantile(vb, (0.025, 0.975)), strict=True))
                | dict(change=v - r)
                | dict(
                    zip(
                        ("change_lo95", "change_hi95"),
                        np.quantile(vb - rb, (0.025, 0.975)),
                        strict=True,
                    )
                )
            )
    return rows


def main():
    rows = []
    for year in YEARS:
        d, X = sites(year)
        for name in OUTCOMES:
            runs = Parallel(3)(delayed(one)(d, X, name, r) for r in range(REPEATS))
            L = runs[0].copy()
            c = [*MODELS, "mean", "group mean"]
            L[c] = np.mean([r[c].to_numpy() for r in runs], 0)
            rows += summary(L, dict(year=year, outcome=name))
            t = pd.DataFrame(rows)
            t = t[(t.year == year) & (t.outcome == name)]
            print(t.drop(columns=["year"]).round(1).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "explained.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
