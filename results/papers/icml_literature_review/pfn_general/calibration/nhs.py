"""Apply a new forecast to existing paths without changing model family or context.
Only aggregate outputs. Each earlier day must have ended before issue.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from base_forecasts import percentiles
from combine_paths import assign, exact
from evaluate import OUT, diagnostic, remove_factor, report, summary
from optimality.certificate import pairwise
from streams import Q13, V2, quantiles


def read(earlier=False, n=28):
    df = pd.read_parquet(V2 / ("inputs/confirm.parquet" if earlier else "cases/d01.parquet"))
    if not earlier:
        df = df[df.eligible & df.split.eq("test")]
    df = df.reset_index(drop=True)
    weather_set = "confirm" if earlier else "test"
    with np.load(V2 / f"inputs/temperature_{weather_set}_d01.npz") as weather:
        np.testing.assert_array_equal(weather["j"], df.j.to_numpy())
        np.testing.assert_array_equal(
            weather["day"].astype("datetime64[D]"), df.day.to_numpy().astype("datetime64[D]")
        )
        assert weather["complete"].all()
    assert (df["first"] - df["last"] == 16).all()
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    with np.load(V2 / "panel.npz") as data:
        assert (pd.DatetimeIndex(data["day"][df["first"]]) == df.day).all()
        y = data["y"][
            df["first"].to_numpy()[:, None] + np.arange(48), df.j.to_numpy()[:, None]
        ].astype(float)
    names = ["flag", "tempclim", "temp"] + ([] if earlier else ["none"])
    folder = V2 / "forecasts" / ("confirm_d01" if earlier else "d01")
    arr = {k: np.load(folder / f"large_c32768_{k}.npy", mmap_mode="r") for k in names}
    assert all(v.shape == (len(df), 48, 13) for v in arr.values())
    valid = df[(df.observed == 48) & ~df.clock_change]
    for j, g in valid.groupby("j", sort=True):
        g = g.sort_values("first")
        t0 = g["first"].to_numpy()
        end = np.searchsorted(t0 + 47, g["last"].to_numpy(), side="right")
        t = np.flatnonzero(end >= n)
        donors = end[t, None] + np.arange(-n, 0)
        assert np.all(t0[donors] + 47 <= g["last"].to_numpy()[t, None])
        days = (g.day.iloc[t] - df.day.min()).dt.days.to_numpy()
        sc = roster.loc[j, "scale_kwh"]
        ids = g.index.to_numpy()
        truth = y[ids] / sc
        assert np.isfinite(truth).all()
        states = {}
        for k, a in arr.items():
            f = a[ids].astype(float).clip(min=0) / sc
            assert np.isfinite(f).all() and (np.diff(f, axis=-1) >= 0).all()
            pits = percentiles(truth, f, Q13)
            probabilities = pits[donors] + np.random.default_rng(413).uniform(
                -1e-8, 1.0e-8, size=donors.shape + (48,)
            )
            z = quantiles(f[t], n, Q13)
            states[k] = (z, probabilities)
        yield dict(family=roster.loc[j, "trust"], dates=days, n=len(t), y=truth[t], states=states)


def one(data, source, updated):
    q0, u = data["states"][source]
    q1, w = data["states"][updated]
    x = assign(u, q0)
    y = data["y"]
    # Under a common information structure, the conditional mean revision
    # should improve squared error by its squared norm, in expectation.
    a = x.mean(1)
    b = q1.mean(1)
    obs = {}

    def energy(x):
        return (x * x).mean(-1)

    for k, f in [("level", lambda z: z), ("increment", lambda z: np.diff(z, axis=-1))]:
        original = energy(f(y - a))
        revision = energy(f(a - b))
        realised = original - energy(f(y - b))
        obs[k + "_old_mse"] = original
        obs[k + "_revision"] = revision
        obs[k + "_gain"] = realised
    paths = {
        "prior": x,
        "rank": assign(x, q1),
        "penalty": exact(x, q1, 4.0),
        "new_history": assign(w, q1),
    }
    paths["pairs"] = pairwise(x, paths["penalty"], lam=4, sweeps=2)
    paths["level"] = remove_factor(x, q1)
    for k, v in paths.items():
        np.testing.assert_array_equal(np.sort(v, axis=1), q0 if k == "prior" else q1)
    return dict(
        n=len(y),
        family=data["family"],
        dates=data["dates"],
        metrics={k: summary(v, y) for k, v in paths.items()},
        diag={k: diagnostic(v, y) for k, v in paths.items()},
        revision=obs,
    )


def audit(results, label):
    rows = []
    for target in ["level", "increment"]:
        vals = np.array(
            [
                [
                    g["revision"][target + "_" + field].mean()
                    for field in ("old_mse", "revision", "gain")
                ]
                for g in results
            ]
        )
        vals = 100 * vals[:, 1:] / vals[:, :1]
        rows.append(
            dict(
                experiment=label,
                target=target,
                expected_if_conditional_means=vals[:, 0].mean(),
                observed_mse_gain=vals[:, 1].mean(),
                site_wins=(vals[:, 1] > 0).sum(),
            )
        )
    return rows


if __name__ == "__main__":
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for earlier in [False, True]:
            data = list(read(earlier))
            combinations = [("tempclim", "temp"), ("flag", "temp")] + (
                [] if earlier else [("none", "flag"), ("none", "temp")]
            )
            for a, b in combinations:
                label = ("early" if earlier else "nhs") + "_" + a + "_" + b
                units = list(pool.map(lambda d: one(d, a, b), data))
                report(units, ["prior", "rank", "new_history", "penalty"], label)
                rows.extend(audit(units, label))
    pd.DataFrame(rows).to_csv(OUT / "revisions.csv", index=False, float_format="%.7f")
