"""One fixed-marginal distribution selected when future decision preferences are unknown.
Output the tradeoff relative to the optimal separate weights and multivariate scores.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "multiscale"))
from moments import *

ROOT = Path(__file__).parent.resolve()
from scipy.optimize import minimize
from ablations import FAMILIES
from run import compute


def loss(w, A):
    return np.einsum("i,kij,j->k", w, A, w)


def minimax(A, offset):
    n = A.shape[1]
    initial = solve(A.mean(0))

    def f(z):
        return z[-1]

    def derivative(z):
        return np.r_[np.zeros(n), 1.0]

    def margins(z):
        return z[-1] + offset - loss(z[:-1], A)

    def gradients(z):
        return np.column_stack([-2 * A @ z[:-1], np.ones(len(A))])

    z0 = np.r_[initial, (loss(initial, A) - offset).max()]
    cons = [
        dict(type="eq", fun=lambda z: z[:-1].sum() - 1, jac=lambda z: np.r_[np.ones(n), 0.0]),
        dict(type="ineq", fun=margins, jac=gradients),
    ]
    r = minimize(
        f,
        z0,
        jac=derivative,
        method="SLSQP",
        constraints=cons,
        bounds=[(0.0, 1.0)] * n + [(None, None)],
        options=dict(ftol=5.0e-12, maxiter=300),
    )
    assert r.success and margins(r.x).min() > -1.0e-7, (r.message, margins(r.x))
    w = r.x[:-1]
    # The dual certificate is the worst-case preference over targets.
    if hasattr(r, "multipliers"):
        a = r.multipliers[1:]
        assert abs(a.sum() - 1) < 2.0e-4 and a.min() > -1.0e-8
        w2 = solve(np.einsum("i,ijk->jk", a, A))
        np.testing.assert_allclose(a @ (loss(w2, A) - offset), r.x[-1], atol=2.0e-6)
    return w


def recipes(A):
    B = np.stack([solve(H) for H in A])
    best = np.array([v @ H @ v for v, H in zip(B, A)])
    compromise = minimax(A[:3], best[:3])
    guaranteed = minimax(A[:3], np.ones(3))
    assert np.max(loss(guaranteed, A[:3])) <= 1.0 + 1.0e-7
    return {
        "history": np.eye(A.shape[1])[0],
        "fixed": solve(A[:3].mean(0)),
        "direct": solve(A[3:].mean(0)),
        "nested": compromise,
        "separate": guaranteed,
        "all_five": minimax(A, best),
        "equal_five": solve(A.mean(0)),
        "peak_only": B[0],
        "mean_only": B[1],
        "ramp_only": B[2],
        "energy_only": B[3],
        "variogram_only": B[4],
    }, best


def study2(task, source):
    tr, te = panels(task, source)
    if source == "archive":

        def gram(panel, train):
            _, _, q = blockscore(panel, train, False)
            return np.concatenate([q[:, :3], q[:, -2:]], 1)

        Q = gram(tr, True)
        R = gram(te, False)
    else:
        _, _, _, Q = compute(tr, True)
        _, _, _, R = compute(te, False)
    m = mass(tr[0])
    L = np.einsum("i,ihjk->hjk", m, Q)
    scl = L[:, 0, 0]
    L = L / scl[:, None, None]
    label = {
        "direct": "energy_variogram",
        "fixed": "average",
        "nested": "minimax",
        "separate": "protect",
    }
    output = []
    weights = []
    for family, names in FAMILIES.items():
        ind = np.array([PATS.index(n) for n in names])
        A = L[:, ind][:, :, ind]
        M, best = recipes(A)
        record = {}
        for name, w in M.items():
            w0 = np.zeros(len(PATS))
            w0[ind] = w
            p = np.einsum("j,ihjk,k->ih", w0, R, w0)
            record[name] = {
                metric: 100 * p[:, j] for j, metric in enumerate(KEYS + ("energy", "variogram"))
            }
            record[name]["scaled_mean"] = (p[:, :3] / scl[:3]).mean(1)
            record[name]["energy_variogram_mean"] = (p[:, 3:] / scl[3:]).mean(1)
            regret = loss(w, A) - best
            weights.append(
                dict(
                    task=task,
                    source=source,
                    family=family,
                    method=label.get(name, name),
                    worst_excess=regret[:3].max(),
                    worst_excess_five=regret.max(),
                    worst_relative=loss(w, A[:3]).max(),
                    **dict(zip(PATS, w0)),
                )
            )
        tab = comparisons(task, te[0], record, 14).replace({"method": label, "ref": label})
        tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
        tab["source"] = source
        tab["family"] = family
        if source != "archive":
            orig = pd.read_csv(ROOT.parent / "neural_load" / f"{task}_{source}_ablation.csv")
            chk = orig[
                (orig.family == family) & (orig.method == "static") & (orig.ref == "history")
            ].set_index("metric")
            new = tab.query('ref=="history" and method=="average"').set_index("metric")
            np.testing.assert_allclose(chk.loc[new.index, "mean"], new["mean"], rtol=5.0e-6)
        output.append(tab)
    res = pd.concat(output, ignore_index=True)
    res.to_csv(ROOT / (task + "_" + source + "_scores.csv"), index=False)
    pd.DataFrame(weights).to_csv(ROOT / (task + "_" + source + "_weights.csv"), index=False)
    print(
        task,
        source,
        res.query(
            'ref=="history" and family=="smooth_only" and metric in ("peak","total","ramp","scaled_mean","energy_variogram_mean")'
        )
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[2:]:
        study2(task, sys.argv[1])
