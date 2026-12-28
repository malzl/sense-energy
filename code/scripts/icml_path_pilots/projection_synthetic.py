"""Finite-support projection and sharp LP bounds on known stochastic processes."""

import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, linprog

DEST = Path(__file__).resolve().parents[3] / "results/experiments/icml_path_pilots/projection"


def laws(x):
    states = np.arange(4)
    for model in ["switching", "sawtooth", "spikes", "persistent"]:
        if model == "switching":
            # Regime flips with probability 0.18. Regime-specific probabilities
            # over four levels include measurement noise.
            out = np.zeros(len(x))
            emission = np.array([[0.64, 0.27, 0.07, 0.02], [0.02, 0.08, 0.23, 0.67]])
            for r in product([0, 1], repeat=4):
                p = 0.5 * np.where(np.diff(r) != 0, 0.18, 0.82).prod()
                out += p * emission[np.array(r), x].prod(1)
        elif model == "sawtooth":
            out = np.ones(len(x)) * 0.25
            for t in range(1, 4):
                out *= 0.8 * ((x[:, t] - x[:, t - 1]) % 4 == 1) + 0.2 / 4
        elif model == "spikes":
            out = np.array([0.56, 0.36, 0.065, 0.015])[x].prod(1)
        else:
            out = np.zeros(len(x))
            for z in states:
                out += 0.25 * np.prod(0.8 * (x == z) + 0.2 / 4, axis=1)
        assert np.isclose(out.sum(), 1.0) and (out > 0.0).all()
        yield model, out


def functionals(x):
    # Battery power 1, total energy 2, four unit time intervals.
    s = np.sort(x, axis=1)[:, ::-1]
    ceiling = np.maximum.reduce(
        (s[:, 0] - 1, ((s.cumsum(1) - 2) / np.arange(1, 5)).max(1), np.zeros(len(s)))
    )
    return dict(
        ramp=np.abs(np.diff(x, axis=1)).max(1),
        peak_time=x.argmax(1) + 1,
        duration=(x >= 0.9 * x.max(1, keepdims=True)).sum(1),
        passage=np.where(x >= 2, np.arange(1, 5), 5).min(1),
        battery=ceiling,
    )


def queries(x):
    values = [x[:, i] for i in range(4)]

    def emit(tag):
        rows = []
        for f in values:
            rows.append((f[:, None] <= np.arange(int(f.max()))).astype(float))
        return tag, np.column_stack(rows), np.cumsum([0] + [r.shape[1] for r in rows])

    yield emit("marginals")
    for j in range(3):
        v = x[:, j : j + 2]
        values.extend((v.max(1), v.min(1)))
    yield emit("adjacent")
    for width in [2, 3, 4]:
        for j in range(5 - width):
            v = x[:, j : j + width]
            values.append(v.sum(1))
            if width > 2:
                values.extend((v.max(1), v.min(1)))
    yield emit("windows")
    values.extend(np.abs(np.diff(x, axis=1)).T)
    yield emit("increments")
    values.append(functionals(x)["ramp"])
    yield emit("ramp")


def bounds(B, prob, c):
    A = np.vstack([np.ones(len(B)), B.T])
    rhs = A @ prob
    opt = []
    gaps = []
    for sign in [1, -1]:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*", category=OptimizeWarning
            )
            sol = linprog(
                c * sign,
                A_eq=A,
                b_eq=rhs,
                method="highs",
                options={
                    "threads": 1,
                    "primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10,
                },
            )
        assert sol.success
        residual = np.abs(A @ sol.x - rhs).max()
        dual_slack = c * sign - sol.eqlin.marginals @ A
        gap = sol.fun - sol.eqlin.marginals @ rhs
        assert min(dual_slack.min(), sol.x.min()) >= -1e-8 and residual < 1e-8 and abs(gap) < 1e-8
        opt.append(sign * sol.fun)
        gaps.append(max(residual, abs(gap), -dual_slack.min(), -sol.x.min()))
    lower, upper = opt
    assert lower - 1e-8 <= c @ prob <= upper + 1e-8
    return dict(lower=lower, upper=upper, width=upper - lower, truth=c @ prob, lp_error=max(gaps))


def project_hull(B, raw):
    """Minimum squared distance to a finite convex hull by affine corrections."""
    ix = np.array([((B - raw) ** 2).sum(1).argmin()])
    p = np.ones(1)
    for _ in range(500):
        f = p @ B[ix]
        d = raw - f
        gain = (B - f) @ d
        j = gain.argmax()
        if gain[j] < 1e-10:
            assert abs(p.sum() - 1) < 1e-10 and p.min() >= -1e-12
            return f, 2 * gain[j]
        ix = np.r_[ix, j]
        p = np.r_[p, 0.0]
        while True:
            D = B[ix[1:]] - B[ix[0]]
            z = np.linalg.lstsq(D.T, raw - B[ix[0]], rcond=None)[0]
            cand = np.r_[1.0 - z.sum(), z]
            if cand.min() > -1e-13:
                p = np.maximum(0.0, cand)
                p /= p.sum()
                break
            neg = cand < 0
            alpha = np.min(p[neg] / (p[neg] - cand[neg]))
            p += (cand - p) * alpha
            ix, p = ix[p > 1e-13], p[p > 1e-13]
            p /= p.sum()
    raise AssertionError("Affine corrections failed to converge")


def main():
    x = np.array(list(product(np.arange(4), repeat=4)))
    queries_and_cuts = list(queries(x))
    rng = np.random.default_rng(744)
    rows = []
    tests = []
    for tag, p in laws(x):
        print(tag, flush=True)
        for family, B, _ in queries_and_cuts:
            for outcome, values in functionals(x).items():
                rows.append(dict(law=tag, family=family, target=outcome, **bounds(B, p, values)))
        _, A, cuts = queries_and_cuts[-1]
        truth = p @ A
        for rep in range(16):
            raw = np.zeros(A.shape[1])
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                ix = rng.choice(len(p), size=32, p=p)
                raw[lo:hi] = A[ix, lo:hi].mean(0)
            for family, B, _ in queries_and_cuts:
                y = raw[: B.shape[1]]
                target = truth[: B.shape[1]]
                z, gap = project_hull(B, y)
                a = ((B - y) ** 2).sum(1)
                b = ((B - z) ** 2).sum(1)
                guarantee = ((y - z) ** 2).sum() - gap
                assert (a - b).min() >= guarantee - 1e-9 and guarantee >= -1e-9
                s = (target * (1 - target)).sum()
                assert np.isclose(a @ p, s + np.square(y - target).sum())
                tests.append(
                    dict(
                        law=tag,
                        family=family,
                        rep=rep,
                        raw=a @ p,
                        fit=b @ p,
                        bayes=s,
                        gap=gap,
                        cert=guarantee,
                        min_gain=(a - b).min(),
                    )
                )
    lp = pd.DataFrame(rows)
    risk = pd.DataFrame(tests)
    assert (lp.groupby(["law", "target"], sort=False).width.diff().dropna() <= 1e-7).all()
    agg = risk.groupby(["law", "family"], sort=False).mean(numeric_only=True).drop(columns="rep")
    agg["gain"] = 100 * (1 - agg.fit / agg.raw)
    agg["excess_gain"] = 100 * (1 - (agg.fit - agg.bayes) / (agg.raw - agg.bayes))
    DEST.mkdir(parents=True, exist_ok=True)
    lp.to_csv(DEST / "synthetic_bounds.csv", index=False)
    risk.to_csv(DEST / "synthetic_repeats.csv", index=False)
    agg.to_csv(DEST / "synthetic.csv")
    print(
        lp.pivot_table(index=["law", "family"], columns="target", values="width", sort=False).round(
            5
        )
    )
    print(agg.round(5))
    print("max errors", lp.lp_error.max(), risk.gap.max(), flush=True)


if __name__ == "__main__":
    main()
