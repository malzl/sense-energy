"""Spatial variation in the calibration of daily peak forecasts one day ahead."""

# ruff: noqa: E402 -- limit numerical threads before the scientific imports.
import os
import sys
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PARENT = Path("results/papers/clinical_forecasting/proximity").resolve()
sys.path.insert(0, str(PARENT))

from compute import DRAWS, SEED, crps13, geography, load_panel, np, pd
from conditional_peaks import estimate
from peak_calibration import extract

COMPONENTS = 4
PERMUTATIONS = 19
SHRINKAGE = 10.0
LENGTH = 60.0


def spatial_basis(roster):
    """Four leading modes of the centred spatial covariance between sites."""
    distances, _ = geography(roster)
    u = np.sqrt(3.0) * distances / LENGTH
    kernel = (1 + u) * np.exp(-u)
    centred = kernel - kernel.mean(0) - kernel.mean(1)[:, None] + kernel.mean()
    values, vectors = np.linalg.eigh(centred)
    assert values[-COMPONENTS] > 1e-8
    modes = vectors[:, -COMPONENTS:] * np.sqrt(values[-COMPONENTS:] / SHRINKAGE)
    np.testing.assert_allclose(modes.sum(0), 0, atol=1.0e-10)
    return modes


def design(sites, shape, eye, basis):
    terms = [eye[sites], shape]
    if basis is not None:
        spatial = basis[sites, :, None] * shape[:, None, :]
        terms.append(spatial.reshape(len(sites), -1))
    return np.column_stack(terms)


def evaluate():
    a, r = load_panel()
    r = r.sort_values("j")
    basis_true = spatial_basis(r)
    rng = np.random.default_rng(SEED)
    fits = {"shared_slopes": None, "geographic": basis_true}
    for k in range(PERMUTATIONS):
        fits[f"permuted_{k + 1:02d}"] = basis_true[rng.permutation(len(r))]

    train, scale, x = extract(True, "site", "temp", a, r, features=True)
    mask = np.isfinite(train[..., 0])
    i = np.nonzero(mask)[1]
    y, q = train[..., 0][mask], train[..., 1:][mask]
    width = np.maximum(0.01 * scale[i], q[:, 11] - q[:, 1])
    assert len(y) == 23640 and len(scale) == 77 and mask.any(0).all()
    centre, sd = x[mask].mean(0), x[mask].std(0)
    predictors = np.clip((x[mask] - centre) / sd, -5, 5)
    assert np.isfinite(predictors).all()
    eye = np.eye(len(scale)) * np.sqrt(len(scale))
    coefficients = {}
    for name, basis in fits.items():
        coefficients[name] = estimate(y, q, width, scale, design(i, predictors, eye, basis), i)
        print("Fitted", name, flush=True)

    test, sc, xt = extract(False, "site", "temp", a, r, features=True)
    np.testing.assert_array_equal(sc, scale)
    score = np.isfinite(test[..., 0])
    j = np.nonzero(score)[1]
    actual, base = test[..., 0][score], test[..., 1:][score]
    ht = np.maximum(0.01 * scale[j], base[:, 11] - base[:, 1])
    assert len(actual) == 21240 and score.any(1).sum() == 311 and score.any(0).all()
    forecast = np.clip((xt[score] - centre) / sd, -5, 5)
    assert np.isfinite(forecast).all()

    def evaluate_forecasts(z):
        assert np.isfinite(z).all() and (np.diff(z, axis=1) >= 0).all()
        out = np.zeros((*score.shape, 3))
        out[score] = np.column_stack(
            [
                100 * crps13(actual, z) / scale[j],
                100 * ((actual >= z[:, 1]) & (actual <= z[:, 11])),
                100 * (z[:, 11] - z[:, 1]) / scale[j],
            ]
        )
        return out

    results = {"original": evaluate_forecasts(base)}
    for name, basis in fits.items():
        adjustment = design(j, forecast, eye, basis) @ coefficients[name].T
        med = base[:, 6, None]
        z = (
            med
            + ht[:, None] * adjustment[:, 0, None]
            + np.clip(1 + adjustment[:, 1, None], 0.2, 3) * (base - med)
        )
        results[name] = evaluate_forecasts(np.maximum(z, 0))
    permutations = [name for name in fits if name.startswith("permuted_")]
    results["mean_permuted"] = np.mean([results[name] for name in permutations], axis=0)
    by_site = {k: v.sum(0) / score.sum(0)[:, None] for k, v in results.items()}
    tab = pd.DataFrame(
        [
            dict(model=k, crps=v[:, 0].mean(), coverage=v[:, 1].mean(), width=v[:, 2].mean())
            for k, v in by_site.items()
        ]
    )
    output = []
    contrasts = [
        ("shared_slopes", "original"),
        ("geographic", "original"),
        ("geographic", "shared_slopes"),
        ("mean_permuted", "shared_slopes"),
        ("geographic", "mean_permuted"),
    ]
    for block in (7, 14, 28):
        n = (len(score) + block - 1) // block
        w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS)[
            :, np.arange(len(score)) // block
        ]
        den = w @ score
        ok = (den > 0).all(1)
        owner = r.trust.to_numpy()
        for model, ref in contrasts:
            for idx, metric in enumerate(["crps", "coverage", "width"]):
                delta = by_site[model][:, idx] - by_site[ref][:, idx]
                diff = results[model][:, :, idx] - results[ref][:, :, idx]
                dist = ((w[ok] @ diff) / den[ok]).mean(axis=1)
                lo, hi = np.quantile(dist, [0.025, 0.975])
                omitted = [delta[owner != trust].mean() for trust in np.unique(owner)]
                output.append(
                    dict(
                        model=model,
                        reference=ref,
                        metric=metric,
                        block=block,
                        estimate=by_site[model][:, idx].mean(),
                        base=by_site[ref][:, idx].mean(),
                        change=delta.mean(),
                        lo=lo,
                        hi=hi,
                        lower=np.sum(delta < 0),
                        omit_min=min(omitted),
                        omit_max=max(omitted),
                        sites=len(r),
                        training_days=len(y),
                        test_days=len(actual),
                        dates=score.any(1).sum(),
                        draws=ok.sum(),
                    )
                )
    pairs = pd.DataFrame(output)
    reference = (
        pd.read_csv(PARENT / "conditional_peaks.csv")
        .query(
            "target=='site' and inputs=='temp' and model=='shared_slopes' and reference=='original'"
        )
        .sort_values(["metric", "block"])
    )
    current = pairs.query("model=='shared_slopes' and reference=='original'").sort_values(
        ["metric", "block"]
    )
    columns = [
        "estimate",
        "base",
        "change",
        "lo",
        "hi",
        "lower",
        "omit_min",
        "omit_max",
        "units",
        "training_days",
        "test_days",
        "dates",
        "draws",
    ]
    np.testing.assert_allclose(
        current.rename(columns={"sites": "units"})[columns], reference[columns], rtol=0, atol=1.0e-7
    )
    tab.to_csv(HERE / "scores.csv", index=False)
    pairs.to_csv(HERE / "contrasts.csv", index=False)
    print(tab.round(6).to_string(index=False))
    print(pairs.query("block==14 or metric=='crps'").round(6).to_string(index=False))


if __name__ == "__main__":
    evaluate()
