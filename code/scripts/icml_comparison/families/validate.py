"""Second calculation of the estimates from fold-level scores."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
NOTE = ROOT / "results/papers/icml_forecast_families"
FOLDS = ROOT / "results/experiments/icml_comparison/families"


def benefit(x):
    return 100 * (1 - x[1] / x[0])


def audit(model, src, n, later, table):
    expected = {}
    for arm in ["fixed", "alternate"]:
        cr = np.zeros((9, 2))
        keep = cr.copy()
        future = np.zeros(2)
        with np.load(FOLDS / f"{model}-{src}-base.npz") as p:
            initial = p["future"].astype(float).mean(0)
        fits = []
        for path in FOLDS.glob(f"{model}-{src}-*-*-{arm}.npz"):
            with np.load(path) as a:
                raw = a["cr"]
                assert raw.shape == (6, n, 2)
                vs = a["val"]
                i = np.stack([r[vs].mean() for r in raw]).argmin()
                j = np.stack([r[vs, 0].mean() for r in raw]).argmin()
                assert int(a["best"]) == i
                other = "alternate" if arm == "fixed" else "fixed"
                with np.load(str(path).replace(f"-{arm}.npz", f"-{other}.npz")) as b:
                    shared = (
                        raw[:, vs].mean((1, 2), dtype=float)
                        + b["cr"][:, vs].mean((1, 2), dtype=float)
                    ).argmin()
                z = raw[[0, 1, 2, 3, 4, 5, i, j, shared]].astype(float)
                cr += z[:, a["train"]].sum(1)
                keep += z[:, a["test"]].sum(1)
                assert a["future"].shape == (later, 2)
                future += a["future"].astype(float).sum(0)
                fits.append(int(a["seed"]))
        assert len(set(fits)) == 20
        cr /= n * 12
        keep /= n * 4
        future /= 20 * later
        for t, x, y in zip(
            ["0", "1", "2", "4", "8", "16", "selected", "early_selection", "shared"],
            cr,
            keep,
            strict=True,
        ):
            for m, val in [
                ("train", benefit(x)),
                ("held", benefit(y)),
                ("gap_pp", benefit(y) - benefit(x)),
                ("R_early", y[0] - x[0]),
                ("R_mid", y[1] - x[1]),
                ("difference", y[0] - x[0] - y[1] + x[1]),
            ]:
                expected[t, arm, m] = val
        for m, val in [
            ("early", future[0]),
            ("midnight", future[1]),
            ("benefit", benefit(future)),
            ("change_in_benefit", benefit(future) - benefit(initial)),
            ("difference_in_gains", (initial[0] - future[0]) - (initial[1] - future[1])),
            ("gain_early", benefit([initial[0], future[0]])),
            ("gain_midnight", benefit([initial[1], future[1]])),
        ]:
            expected["later", arm, m] = val
    for t in ["selected", "early_selection", "shared", "1", "2", "4", "8", "16"]:
        for m in ["difference", "gap_pp"]:
            expected[t, "contrast", m] = expected[t, "fixed", m] - expected[t, "alternate", m]
    for m in ["early", "midnight"]:
        expected["later", "contrast", m] = benefit(
            [expected["later", a, m] for a in ["fixed", "alternate"]]
        )
    for key, v in expected.items():
        np.testing.assert_allclose(table.loc[(model, src, *key), "value"], v, atol=1.0e-9, rtol=0.0)
    return len(expected)


def main():
    df = pd.read_csv(NOTE / "tables/estimates.csv").set_index(
        ["model", "source", "stage", "arm", "metric"]
    )
    assert np.isfinite(df.to_numpy()).all() and (df.lo <= df.hi).all()
    checks = 0
    for model in ["t0", "t3"]:
        checks += audit(model, "sense", 1986, 19950, df)
        checks += audit(model, "uci", 2400, 27760, df)
    print(checks, "aggregate fields verified independently")


if __name__ == "__main__":
    main()
