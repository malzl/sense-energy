"""Compare direct maxima, rank paths and full native quantiles at fixed issue dates."""

import sys

import numpy as np
import pandas as pd
from decisions import benefits, dot, meta, paired, screen, summarize
from study import (
    BASE,
    CACHE,
    V2,
    acute,
    cohorts,
    crps13,
    masks,
    native,
    native13,
    paths,
    readmodel,
    scale,
    w,
    write,
)

TAU = w.TAU


def expand(q, levels, rank, grid_reps=20):
    """Refine the 28 donor rank cells. Same sub-ranks across the marginal specifications."""
    n = len(q)
    rng = np.random.default_rng(413)
    idx = np.searchsorted(levels, TAU)
    np.testing.assert_array_equal(levels[idx], TAU)
    grid = (np.arange(28 * grid_reps) + 0.5) / (28 * grid_reps)
    assert grid.min() < 0.001
    out = {}
    times = {}
    for i in range(0, n, 48):
        sl = slice(i, i + 48)
        x = q[sl]
        r = rank[sl]
        # Independent permutations of strata within each rank bin at each slot.
        sub = rng.random((*r.shape, grid_reps), dtype=np.float32).argsort(-1)
        order = (r[:, :, :, None] * grid_reps + sub).reshape(len(x), 48, -1)
        np.testing.assert_array_equal(
            np.sort(order[0], axis=1), np.broadcast_to(np.arange(len(grid)), (48, len(grid)))
        )
        for key, z, lev in [("13 levels", x[..., idx], TAU), ("full", x, levels)]:
            for size, coordinates, at in [(28, w.GRID, r), (len(grid), grid, order)]:
                k = f"{key} x {size}"
                val = w.interpolate(coordinates, lev, z)
                draws = np.take_along_axis(val, at, axis=2)
                peaks = np.sort(draws.max(1), axis=1)
                out.setdefault(k, []).append(w.interpolate(levels, coordinates, peaks))
                times.setdefault(k, []).append(w.timing(draws).mean(2))
    return {k: np.concatenate(v) for k, v in out.items()}, {
        k: np.concatenate(v) for k, v in times.items()
    }


def saved(sub):
    for folder, filename, index, keys in [
        (
            "direct",
            "forecasts",
            "case_index",
            [
                "historical",
                "historical_refit",
                "direct_lightgbm",
                "direct_lightgbm_refit",
                "chronos_daily",
            ],
        ),
        (
            "dependence",
            "test_peak_forecasts",
            "case",
            ["q_historical_normal", "q_historical_280_normal", "q_historical_280_flat"],
        ),
        ("calibration", "test_peak_forecasts", "case", ["q_normal_shared", "q_flat_shared"]),
    ]:
        with np.load(BASE / f"{folder}/{filename}.npz") as z:
            ix = pd.Index(z[index]).get_indexer(sub.index)
            assert ix.min() >= 0
            np.testing.assert_allclose(z["levels"], TAU)
            for k in keys:
                yield k, (z[k][ix].astype(float), TAU)


def clinical(test, sub):
    with np.load(CACHE / "clinical_slots.npz") as z:
        ids = z["ids"]
        ix = pd.Index(ids).get_indexer(sub.index)
        assert ix.min() >= 0
        np.testing.assert_array_equal(ids, test.index[~test.clock_change & test.observed.eq(48)])
        q = z["q"]
        levels = z["levels"]
        fresh = np.full((len(test), 48, len(TAU)), np.nan, dtype="float32")
        fresh[ids] = q[..., np.searchsorted(levels, TAU)]
        return fresh, q[ix], levels


def prepare(test, sub, all_sites):
    if all_sites:
        direct, levels = native("clinical_max", sub)
        fresh, q, lev = clinical(test, sub)
    else:
        direct, levels = native("max", sub)
        fresh = native13(test, sub)
        q, lev = native("slots", sub)
    np.testing.assert_array_equal(levels, lev)
    assert np.isfinite(direct).all() and np.isfinite(q).all() and (np.diff(q, axis=2) >= 0).all()
    raw, rank = paths(test, sub, fresh)
    pred = dict(saved(sub))
    pred["native maximum"] = (direct, levels)
    extended, timing = expand(q, levels, rank)
    for k, z in extended.items():
        pred[k] = (z, levels)
    # Back-check interpolation of the published 28-sample representation.
    np.testing.assert_allclose(timing["13 levels x 28"], w.timing(raw).mean(2))
    np.testing.assert_allclose(
        w.interpolate(TAU, levels, extended["13 levels x 28"]),
        w.interpolate(TAU, w.GRID, np.sort(raw.max(1), axis=1)),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    return pred, timing, q, levels


def run(all_sites):
    _, test, sub = w.panel()
    if not all_sites:
        sub = sub[sub.j.isin(acute)]
    prefix = "" if all_sites else "private/"
    pred, timing, q, levels = prepare(test, sub, all_sites)
    j = sub.j.to_numpy()
    d = sub.d.to_numpy()
    raw = w.y[d, j]
    y = raw.max(1)
    ref = (w.date >= "2023-06") & (w.date < "2025-06") & ~w.clock
    with np.load(V2 / "inputs/temperature_test_d01.npz") as f:
        t = f["past"].reshape(-1, 48, 77).astype(float)
    groups = masks(sub, False, {"all": np.ones(len(j), bool)})
    for label, sl, p in [
        ("hot afternoon", slice(24, 36), 0.90),
        ("cold morning", slice(16, 24), 0.10),
    ]:
        u = t[:, sl].mean(1)
        cut = np.quantile(u[ref], p, axis=0)[j]
        groups[label] = u[d, j] > cut if p > 0.5 else u[d, j] < cut
    threshold = np.array(
        [
            np.quantile(w.y[(w.date < "2025-06") & w.valid[:, site], site].max(1), 0.9)
            for site in range(len(w.r))
        ]
    )[j]
    groups["high peak"] = y > threshold
    summary = []
    pairs = []
    diag = []
    wins = []
    sets = {"all sites": np.ones(len(j), bool)} if all_sites else {}
    acute_mask = np.isin(j, acute)
    sets.update({k: v & acute_mask for k, v in cohorts(j).items()})
    step, _ = screen(sub[acute_mask], False)
    sets["acute without steps"] = acute_mask.copy()
    sets["acute without steps"][acute_mask] = ~step
    archived = readmodel(w.MODELS[w.ISSUED])[sub.index]

    def tail(level):
        return 100 * (y > q[:, :, np.searchsorted(levels, level)].max(1))

    ceiling = {
        "above95_archive": 100 * (y > archived[:, :, -1].max(1)),
        "above95": tail(0.95),
        "above99": tail(0.99),
        "above999": tail(0.999),
    }
    width = q[:, :, np.searchsorted(levels, 0.9)] - q[:, :, np.searchsorted(levels, 0.1)]
    ceiling.update(
        half_hour_coverage=100
        * (
            (raw >= q[:, :, np.searchsorted(levels, 0.1)])
            & (raw <= q[:, :, np.searchsorted(levels, 0.9)])
        ).mean(1),
        half_hour_width=100 * width.mean(1) / scale[j],
        mean_abs_change_13=100
        * np.abs(q[..., np.searchsorted(levels, TAU)] - archived).mean((1, 2))
        / scale[j],
    )

    # Compute all-grid half-hour CRPS in case batches to bound working memory.
    def half_loss(x, lev):
        scores = []
        for i in range(0, len(j), 400):
            sl = slice(i, i + 400)
            scores.append(
                crps13(raw[sl].ravel(), x[sl].reshape(-1, len(lev)), lev).reshape(-1, 48).mean(1)
            )
        return 100 * np.concatenate(scores) / scale[j]

    ceiling["half_hour_crps_full"] = half_loss(q, levels)
    ceiling["half_hour_crps13"] = half_loss(q[..., np.searchsorted(levels, TAU)], TAU)
    stats = {}
    for model, (forecast, lev) in pred.items():
        assert (np.diff(forecast, axis=1) >= -1.0e-7).all()
        common = w.interpolate(TAU, lev, forecast)
        lo = common[:, 1]
        hi = common[:, -2]
        metrics = dict(
            crps=100 * crps13(y, forecast, lev) / scale[j],
            crps13=100 * crps13(y, common) / scale[j],
            mae=100 * np.abs(y - common[:, 6]) / scale[j],
            coverage=100 * ((lo <= y) & (y <= hi)),
            width=100 * (hi - lo) / scale[j],
            high_miss=100 * (y > hi),
            low_miss=100 * (y < lo),
            q95_loss=100
            * np.maximum(0.95 * (y - common[:, -1]), -0.05 * (y - common[:, -1]))
            / scale[j],
        )
        if len(lev) > 13:
            low, high = forecast[:, np.searchsorted(lev, [0.01, 0.99])].T
            metrics.update(
                cover98=100 * ((low <= y) & (y <= high)), above999=100 * (y > forecast[:, -1])
            )
        stats[model] = metrics
    peak_saving = 100 * benefits(raw) / y[:, None]
    truth = w.timing(raw)
    timed = {}
    for name, p in timing.items():
        prob = w.windows(p, 4, "uniform")
        timed[name] = dict(
            time_crps_h=w.score(p, truth),
            capture=100 * dot(prob, w.mass(truth, 4)),
            reduction=dot(prob, peak_saving),
        )
    for group, mask in sets.items():
        for label, sel in groups.items():
            take = sel & mask
            if not take.any():
                continue
            base = dict(group=group, sample=label, **meta(sub, take))

            def means(m, take=take):
                return dict(
                    zip(m, summarize(sub, take, np.column_stack(list(m.values()))), strict=True)
                )

            diag.append(
                dict(
                    **base,
                    **means(ceiling),
                    **{
                        k + "_pooled": v[take].mean()
                        for k, v in ceiling.items()
                        if k.startswith("above")
                    },
                )
            )
            for model, metrics in stats.items():
                summary.append(dict(**base, model=model, **means(metrics)))
            for model, metrics in timed.items():
                wins.append(dict(**base, model=model, **means(metrics)))
            if group in ("all sites", "acute") and label == "all":
                for a, b in [
                    ("native maximum", "historical"),
                    ("native maximum", "13 levels x 28"),
                    ("native maximum", "q_normal_shared"),
                    ("native maximum", "q_flat_shared"),
                    ("native maximum", "full x 28"),
                    ("native maximum", "full x 560"),
                    ("native maximum", "direct_lightgbm_refit"),
                    ("full x 560", "historical"),
                    ("full x 560", "13 levels x 560"),
                    ("full x 560", "q_historical_normal"),
                    ("full x 560", "q_normal_shared"),
                    ("full x 560", "full x 28"),
                ]:
                    metrics = ["crps", "crps13", "coverage", "mae", "width"]
                    diffs = np.column_stack([stats[a][k] - stats[b][k] for k in metrics])
                    out = paired(sub, take, diffs)
                    for i, k in enumerate(metrics):
                        pairs.append(
                            dict(
                                **base,
                                model=a,
                                reference=b,
                                metric=k,
                                **out.iloc[i].drop(labels="better").to_dict(),
                            )
                        )
    for name, rows in [
        ("peaks", summary),
        ("peak_pairs", pairs),
        ("tails", diag),
        ("path_timing", wins),
    ]:
        write(prefix + name, rows)


if __name__ == "__main__":
    run("--acute" not in sys.argv)
