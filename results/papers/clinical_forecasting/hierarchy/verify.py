"""Numerical checks and sensitivity to the number of earlier joint days.

Run after compute.py. Exports only aggregate differences on identical trust-days.
"""

import compute as main
import numpy as np
import pandas as pd

H = main.H
WINDOWS = (14, 28, 56)


def verify_scores():
    # Independent integral over outcomes of squared CDF errors with endpoint atoms.
    rng = np.random.default_rng(H.SEED)
    for n in (1, 48):
        y = rng.exponential(1000, size=(250, n))
        q = np.sort(rng.exponential(1000, size=(250, n, 13)), axis=-1)
        for z in (q, np.round(q / 50) * 50, np.repeat(y[..., None], 13, axis=-1)):
            err = np.maximum(z[..., 0] - y, 0) + np.maximum(y - z[..., -1], 0)
            for i, dt in enumerate(np.diff(H.TAU)):
                dx = z[..., i + 1] - z[..., i]
                u = H.TAU[i]
                t = np.clip((y - z[..., i]) / np.where(dx > 0, dx, 1), 0, 1)
                err += dx * (
                    u * u + u * dt + dt * dt / 3 + (1 - 2 * u) * (1 - t) - dt * (1 - t * t)
                )
            assert np.max(abs(err.mean(1) - H.score(y, z, 100)[:, 0])) < 1e-8
    levels = pd.read_csv(main.HERE / "scores.csv")
    levels["key"] = levels.model + "_" + levels.arm + "_" + levels.method
    levels = levels.set_index(["key", "target"])
    pairs = pd.read_csv(main.HERE / "pairs.csv")
    for row in pairs.itertuples():
        a = levels.loc[(row.a, row.target), row.metric]
        b = levels.loc[(row.b, row.target), row.metric]
        assert abs(a - b - row.estimate) < 2e-8
    print("Integrated CDF and", len(pairs), "paired rows passed")
    return levels


def verify_windows():
    levels = verify_scores()
    roster = pd.read_csv(main.R / "roster.csv")
    groups = [g.sort_values("j") for _, g in roster.groupby("trust") if len(g) > 1]
    c = pd.read_parquet(main.R / "cases/d01.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    with np.load(main.R / "panel.npz") as a:
        y = a["y"][c["first"].to_numpy()[:, None] + np.arange(48), c.j.to_numpy()[:, None]].astype(
            float
        )
    c["row"] = c.index
    outcomes = {}
    arms = ("temperature", "flag", "climatology")
    for j, g in enumerate(groups):
        sub = c[c.j.isin(g.j) & ~c.clock_change & c.observed.eq(48)]
        pivot = sub.pivot(index="day", columns="j", values="row").reindex(columns=g.j).dropna()
        days = (pivot.index - main.ORIGIN).days.to_numpy()
        rows = pivot.to_numpy(dtype=int)
        end = np.searchsorted(days, days - 2, side="right")
        for arm in arms:
            file = main.R / "forecasts/d01" / (H.MODELS["chronos", arm] + ".npy")
            q = np.maximum(0, np.load(file, mmap_mode="r")[rows].astype(float))
            for n in WINDOWS:
                curr = np.flatnonzero(end >= n)
                donor = end[curr, None] + np.arange(-n, 0)
                assert (days[donor] <= days[curr, None] - 2).all()
                score = H.evaluate(
                    q, y[rows], curr, donor, g.scale_kwh.to_numpy(), H.SEED + j, False
                )
                for method in ("empirical", "shared_exact"):
                    key = (n, arm, method)
                    if key not in outcomes:
                        outcomes[key] = np.full((main.N, len(groups), 2), np.nan)
                    outcomes[key][days[curr], j] = score[method][..., 0]
    for arm in arms:
        for method in ("empirical", "shared_exact"):
            arr = outcomes[28, arm, method]
            assert np.isfinite(arr[..., 0]).sum() == 1924
            for h, target in enumerate(H.TARGETS):
                ref = levels.loc[("chronos_" + arm + "_" + method, target), "crps"]
                assert abs(np.nanmean(arr[..., h], axis=0).mean() - ref) < 1e-7
    mask = np.isfinite(outcomes[56, "temperature", "empirical"][..., 0])
    assert mask.sum() == 1587
    summary = main.bootstrap(mask)
    results = []
    for n in WINDOWS:
        a = outcomes[n, "temperature", "empirical"]
        for b, coupling in [
            ("flag", "empirical"),
            ("climatology", "empirical"),
            ("temperature", "shared_exact"),
        ]:
            delta = a - outcomes[n, b, coupling]
            for h, target in enumerate(H.TARGETS):
                x = summary(np.where(mask, delta[..., h], np.nan))
                results.append(
                    dict(
                        days=n,
                        cases=mask.sum(),
                        target=target,
                        reference=b,
                        reference_method=coupling,
                        **x,
                    )
                )
    pd.DataFrame(results).to_csv(main.HERE / "windows.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    verify_windows()
