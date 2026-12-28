"""Forward estimates on common hospital and customer days, conditional on the fitted models."""

from pathlib import Path
import numpy as np
import pandas as pd
from analyse import DEST, scores


def weights(g, day, values, block=14, reps=3999):
    _, g = np.unique(g, return_inverse=True)
    b = (day - day.min()) // block
    n, m = g.max() + 1, b.max() + 1
    x = np.zeros((n, m, values.shape[1]))
    np.add.at(x, (g, b), values)
    rng = np.random.default_rng(744103)
    v = rng.exponential(size=(reps, n))
    w = rng.exponential(size=(reps, m))
    out = np.einsum("ij,ik,jkl->il", v, w, x, optimize=True)
    return out


def compare(complete):
    lines = []
    for src in ["sense", "uci"]:
        for design in ["issue", "scale"]:
            pre = f"future_{src}_tiny_718_{design}"
            for regime, ending in [
                ("fixed", "_random_future"),
                ("rotated", "_future_rotated"),
                ("same_start", "_random_future_rotated"),
                ("separate", "_future"),
                ("early", "_random_future_early"),
                ("late", "_random_future_late"),
            ]:
                if regime in ("separate", "early", "late") and design != "issue":
                    continue
                p = DEST / (pre + ending + ".npz")
                if not p.exists():
                    assert not complete
                    continue
                with np.load(p) as f:
                    d = dict(f)
                if regime == "fixed":
                    reference = d
                else:
                    for key in ["future_j", "future_day", "future_group", "site", "group", "day"]:
                        np.testing.assert_array_equal(reference[key], d[key])
                    np.testing.assert_allclose(
                        reference["future_cr_0"], d["future_cr_0"], atol=1.0e-5
                    )
                for e in [0, 4, 16, 64]:
                    if f"future_cr_{e}" not in d:
                        assert not complete
                        continue
                    a = d[f"cr_{e}"]
                    w = reference["bit"]
                    s = scores(a, w)
                    y = d[f"future_cr_{e}"]
                    base = reference[f"future_cr_{e}"]
                    assert np.isfinite(y).all()
                    j = d["future_j"]
                    g = d["future_group"]
                    t = d["future_day"]
                    stats = dict(
                        pooled=100 * (1 - a[:, :, 1].mean() / a[:, :, 0].mean()),
                        own=scores(a, d["bit"])["rate"],
                        tagged_rate=scores(a[d["tagged"]], w[d["tagged"]])["rate"],
                        tagged_cert=scores(a[d["tagged"]], w[d["tagged"]])["cert"],
                        tagged_n=d["tagged"].sum(),
                        sites=len(set(j)),
                        groups=len(set(g)),
                        days=len(set(t)),
                        cases=len(y),
                        laterA=y[:, 0].mean(),
                        laterB=y[:, 1].mean(),
                        later=y.mean(),
                        gain=100 * (1 - y[:, 1].mean() / y[:, 0].mean()),
                        later_change=100 * (1 - y.mean() / base.mean()),
                        wins=sum(y[j == v, 0].mean() > y[j == v, 1].mean() for v in set(j)),
                        min_drop=min(
                            100 * (1 - y[g != v, 1].mean() / y[g != v, 0].mean()) for v in set(g)
                        ),
                        max_drop=max(
                            100 * (1 - y[g != v, 1].mean() / y[g != v, 0].mean()) for v in set(g)
                        ),
                    )
                    for block in [14, 28]:
                        z = weights(g, t, np.column_stack([y, base.mean(1)]), block=block)
                        for name, v in [
                            ("gain", 1 - z[:, 1] / z[:, 0]),
                            ("change", 1 - z[:, :2].mean(1) / z[:, 2]),
                        ]:
                            stats[f"{name}{block}_lo"], stats[f"{name}{block}_hi"] = np.percentile(
                                100 * v, [2.5, 97.5]
                            )
                    lines.append(
                        dict(data=src, design=design, regime=regime, epoch=e, **s, **stats)
                    )
    v = pd.DataFrame(lines)
    if complete:
        assert len(v) == 72
    v.to_csv(DEST / "application.csv", index=False)
    print(
        v[v.epoch == 16][
            [
                "data",
                "design",
                "regime",
                "aa",
                "ab",
                "ba",
                "bb",
                "laterA",
                "laterB",
                "gain",
                "gain14_lo",
                "gain14_hi",
                "wins",
                "later_change",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    import sys

    compare("--complete" in sys.argv)
