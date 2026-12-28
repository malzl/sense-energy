"""Score upper tail probabilities on all eligible forecasts, with thresholds fixed from history."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
A = OUT.parent
sys.path.insert(0, str(A / "direct"))
from common_direct import LEVELS, V2, panel  # noqa: E402
from score import crps13  # noqa: E402


def twcrps(y, q, u):
    """Integral above u of squared difference of CDF and step at y.
    Exact for piecewise linear quantile interpolation. Atoms need no width.
    """
    assert np.min(np.diff(q, axis=1)) >= -1e-8
    # S = 1-F. Integrate S^2, then add integral of (1-2S) below observation.
    y = np.maximum(y, u)
    flat = np.maximum(q[:, 0] - u, 0)
    value = flat + (y - u) - 2 * np.minimum(y - u, flat)
    for i, (low, high) in enumerate(zip(LEVELS[:-1], LEVELS[1:], strict=True)):
        left = q[:, i]
        right = q[:, i + 1]
        a = np.clip(u, left, right)
        b = np.clip(y, left, right)
        slope = (high - low) / np.where(right > left, right - left, 1.0)
        s0 = 1 - low - slope * (a - left)
        s1 = 1 - low - slope * (b - left)
        end = 1 - high
        value += (right - a) * (s0**2 + s0 * end + end**2) / 3 - (b - a) * (s0 + s1)
    assert np.min(value) > -1.0e-6
    return np.maximum(value, 0)


def gather(idx):
    models = {}
    for folder in ("direct", "published"):
        p = A / folder / "forecasts.npz"
        if not p.exists():
            continue
        z = np.load(p)
        assert np.array_equal(z["case_index"], idx) and np.array_equal(z["levels"], LEVELS)
        models.update({k: z[k] for k in z.files if k not in ("case_index", "levels")})
    for folder, keys in [
        (
            "dependence",
            [
                "historical_flat",
                "historical_normal",
                "historical_exponential",
                "blocks_1_flat",
                "blocks_12_flat",
                "gaussian_rolling_flat",
            ],
        ),
        ("calibration", ["flat_raw", "flat_shared", "normal_shared"]),
    ]:
        z = np.load(A / folder / "test_peak_forecasts.npz")
        order = np.argsort(z["case"])
        assert np.array_equal(z["case"][order], idx) and np.array_equal(z["levels"], LEVELS)
        for k in keys:
            q = z["q_" + k][order]
            if k in ["historical_flat", "flat_raw"]:
                np.testing.assert_allclose(q, models["historical"], atol=1.0e-6)
            else:
                models[k] = q
    return models


def main():
    c, test, sub = panel()
    r = pd.read_csv(V2 / "roster.csv").sort_values("j")
    site = sub.j.to_numpy()
    day = sub.slotday.to_numpy()
    scale = r.scale_kwh.to_numpy()[site]
    z = np.load(V2 / "panel.npz")
    wall = pd.to_datetime(z["wall"], unit="ns")[::48]
    pk = z["y"].astype(float).reshape(-1, 48, 77).max(1)
    y = pk[sub.d, site]
    # One day embargo for the 1 June 2025 issue. No incomplete days in history.
    hist = pk[(wall >= "2023-06") & (wall < "2025-05-31") & ~z["clock_change"][::48].astype(bool)]
    counts = np.isfinite(hist).sum(axis=0)
    print("Complete earlier days, min, median, max", counts.min(), np.median(counts), counts.max())
    assert counts.min() >= 90
    models = gather(sub.index)
    mask = np.zeros((342, 77))
    mask[day, site] = 1
    w = (
        np.random.default_rng(413)
        .multinomial(25, np.full(25, 1 / 25), 3999)[:, np.arange(342) // 14]
        .astype(float)
    )
    reps = w @ mask
    ok = (reps > 0).all(axis=1)
    w = w[ok]
    reps = reps[ok]
    rows = []
    for p in (0, 0.90, 0.95, 0.99):
        u = np.nanquantile(hist, p, axis=0)[site] if p > 0 else np.zeros(len(site))

        def evaluate(z):
            zz = np.zeros_like(mask)
            zz[day, site] = z
            return zz.sum(0) / mask.sum(0), w @ zz / reps

        base = None
        for model, q in models.items():
            val = (
                np.mean([twcrps(y, m, u) for m in q], axis=0)
                if q.ndim == 3 and q.shape[1] == len(y)
                else (
                    np.mean([twcrps(y, m, u) for m in q.transpose(1, 0, 2)], axis=0)
                    if q.ndim == 3
                    else twcrps(y, q, u)
                )
            )
            if not p and q.ndim == 2:
                np.testing.assert_allclose(val, crps13(y, q), atol=1.0e-6)
            score = 100 * val / scale
            if model == "historical":
                base = score
            absolute, _ = evaluate(score)
            diff, dd = evaluate(score - base)
            rate, _ = evaluate(y > u)
            for name, keep in [("All", np.ones(77, dtype=bool)), ("Acute", r.acute.to_numpy())]:
                change = diff[keep].mean()
                lo, hi = np.quantile(dd[:, keep].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        group=name,
                        threshold=p,
                        model=model,
                        sites=keep.sum(),
                        n=keep[site].sum(),
                        events=np.sum((y > u) & keep[site]),
                        rate=rate[keep].mean(),
                        score=absolute[keep].mean(),
                        change=change,
                        lo=lo,
                        hi=hi,
                        better=(diff[keep] < 0).sum(),
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "high_peaks.csv", index=False)
    print(d[(d.group == "All") & (d.threshold == 0.95)].round(4).to_string(index=False))
    assert abs(d.score.iloc[0] - 13.33378044) < 1e-7


if __name__ == "__main__":
    main()
