"""Temporal dependence and site peak forecasts on the fixed 21,240 complete site-days.

Run with the project Python from anywhere. Only aggregate outputs are written here.
"""

import os
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
R = PAPER.parents[1] / "experiments/hospital_forecast_v2"
sys.path.insert(0, str(PAPER / "hierarchy"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _paths import TAU, interpolate, score  # noqa: E402

N = 28
MID = (np.arange(N) + 0.5) / N
REPS = 8
SEED = 413
STATS = ("crps", "coverage", "width", "bias", "crps_kwh")
METHODS = ("common28", "shuffle_slots", "shuffle_six_hours", "historical")


def fixed_panel():
    cases = pd.read_parquet(R / "cases/d01.parquet")
    cases = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    with np.load(R / "panel.npz") as a:
        y = a["y"][
            cases["first"].to_numpy()[:, None] + np.arange(48), cases.j.to_numpy()[:, None]
        ].astype(float)
    assert (np.isfinite(y).sum(1) == cases.observed).all()
    roster = pd.read_csv(R / "roster.csv").sort_values("j")
    assert np.array_equal(roster.j, np.arange(77)) and not cases.duplicated(["j", "day"]).any()
    archive = np.load(R / "forecasts/d01/large_c32768_temp.npy", mmap_mode="r")
    assert archive.shape == (*y.shape, 13)
    loss = {m: np.full((342, 77, len(STATS)), np.nan) for m in METHODS}
    draws = {m: np.full((REPS, 77), np.nan) for m in METHODS[1:3]}
    for j, scale in enumerate(roster.scale_kwh):
        g = cases[(cases.j == j) & ~cases.clock_change & cases.observed.eq(48)].sort_values("day")
        d = (g.day - pd.Timestamp("2025-06-01")).dt.days.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        take = np.flatnonzero(end >= N)
        donors = end[take, None] - N + np.arange(N)
        assert donors.min() >= 0 and np.all(
            g.day.to_numpy()[donors] + np.timedelta64(1, "D") <= g.issue.to_numpy()[take, None]
        )
        target = y[g.index]
        assert np.isfinite(target).all()
        truth = target[take].max(axis=1, keepdims=True)
        q = np.maximum(archive[g.index].astype(float), 0)
        assert np.isfinite(q).all() and (np.diff(q, axis=2) >= 0).all()
        residual = (target - q[..., 6]) / np.maximum(0.01 * scale, q[..., 11] - q[..., 1])
        order = residual[donors].transpose(0, 2, 1).argsort(axis=-1, kind="stable")
        marginal = interpolate(MID, TAU, q[take])
        historical = np.take_along_axis(marginal, order.argsort(axis=-1), axis=-1)
        assert np.array_equal(np.take_along_axis(historical, order, axis=-1), marginal)
        slots = d[take]
        loss["historical"][slots, j] = peak_score(truth, historical.max(1), scale)
        loss["common28"][slots, j] = peak_score(truth, marginal.max(1), scale)
        # A common permutation across the 12 slots in each six-hour block commutes
        # with taking its maximum. The array with 4 blocks retains all local ranks.
        blocks = historical.reshape(len(take), 4, 12, N).max(axis=2)
        for control, values in (("shuffle_slots", historical), ("shuffle_six_hours", blocks)):
            scores = []
            for rep in range(REPS):
                rng = np.random.default_rng([SEED, j, values.shape[1], rep])
                # Generator.permuted draws a fresh permutation for each site-day and slot/block.
                randomised = rng.permuted(values, axis=-1)
                if rep == 0:
                    assert np.array_equal(np.sort(randomised, axis=-1), np.sort(values, axis=-1))
                z = peak_score(truth, randomised.max(axis=1), scale)
                draws[control][rep, j] = z[:, 0].mean()
                scores.append(z)
            # Keep each forecast at 28 paths. Average losses, never merge the 8 ensembles.
            loss[control][slots, j] = np.mean(scores, axis=0)
    return loss, draws


def peak_score(y, peaks, scale):
    q = interpolate(TAU, MID, np.sort(peaks, axis=-1))
    assert q.shape == (len(y), 13) and np.all(np.diff(q, axis=-1) >= 0)
    return score(y, q[:, None, :], scale)


def bootstrap(mask, length):
    n = int(np.ceil(len(mask) / length))
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), 3999)[
        :, np.arange(len(mask)) // length
    ]
    denom = weights @ mask
    valid = (denom > 0).all(1)

    def summary(v):
        assert np.array_equal(np.isfinite(v), mask)
        sites = np.nanmean(v, axis=0)
        dist = ((weights @ np.nan_to_num(v))[valid] / denom[valid]).mean(1)
        lo, hi = np.quantile(dist, [0.025, 0.975])
        return sites.mean(), lo, hi

    return summary, valid.sum()


def report(loss, draws):
    mask = np.isfinite(loss["historical"][..., 0])
    assert (mask.sum(), mask.any(1).sum(), mask.any(0).sum()) == (21240, 311, 77)
    anchors = (
        pd.read_csv(PAPER / "analysis/site_peaks.csv")
        .query('model=="temperature"')
        .set_index("method")
    )
    src = pd.read_csv(PAPER / "analysis/peak_pairs.csv")
    anchor = src[
        (src.metric == "crps")
        & (src.forecast == "temperature")
        & (src.method == "historical")
        & (src.reference == "temperature")
        & (src.reference_method == "common28")
    ].iloc[0]
    rows, pairs = [], []
    for length in (14, 7, 28):
        summary, n = bootstrap(mask, length)
        if length == 14:
            for method, stats in loss.items():
                row = dict(method=method, sites=77, days=311, site_days=21240, paths=N, draws=n)
                for k, metric in enumerate(STATS):
                    for suffix, value in zip(
                        ("", "_lo", "_hi"), summary(stats[..., k]), strict=True
                    ):
                        field = metric + suffix
                        row[field] = value
                        if method in ("common28", "historical"):
                            assert abs(anchors.loc[method, field] - value) < 1e-7
                if method in draws:
                    reps = draws[method].mean(axis=1)
                    assert abs(reps.mean() - row["crps"]) < 1e-9
                    row.update(
                        repetitions=REPS,
                        replicate_min=reps.min(),
                        replicate_max=reps.max(),
                        mc_se=reps.std(ddof=1) / np.sqrt(REPS),
                    )
                rows.append(row)
        for a, b in (
            ("historical", "common28"),
            ("historical", "shuffle_slots"),
            ("historical", "shuffle_six_hours"),
            ("shuffle_six_hours", "shuffle_slots"),
            ("shuffle_slots", "common28"),
        ):
            for k, metric in enumerate(STATS[:2]):
                delta = loss[a][..., k] - loss[b][..., k]
                change, lo, hi = summary(delta)
                if (a, b, length, k) == ("historical", "common28", 14, 0):
                    np.testing.assert_allclose(
                        [change, lo, hi], [anchor.change, anchor.lo, anchor.hi], atol=1e-7, rtol=0
                    )
                pairs.append(
                    dict(
                        method=a,
                        reference=b,
                        metric=metric,
                        block=length,
                        draws=n,
                        change=change,
                        lo=lo,
                        hi=hi,
                        sites_lower=(np.nanmean(delta, axis=0) < 0).sum(),
                    )
                )
    for name, records in (("scores", rows), ("pairs", pairs)):
        df = pd.DataFrame(records)
        df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.8f")
        print(df.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    report(*fixed_panel())
