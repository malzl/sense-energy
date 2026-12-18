"""CPU development comparison of cached day-ahead forecast updates.

The calendar-only prior and the temperature model use forecasts available by issue.
The archived climate prior used leave-year-out *weather* including later years.
Treat its comparisons as retrospective diagnostics only. No shared rule is fitted.
"""

from __future__ import annotations

from zipfile import ZipFile

import numpy as np
import pandas as pd
from split import OLD, ROOT, reserved

START = pd.Timestamp("2024-06-01")
STOP = pd.Timestamp("2025-05-30")
DEST = ROOT / "results/experiments/icml_2027"
LEVELS = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
N = 28
METRICS = ("slot", "total", "peak", "increment", "ramp")
SOURCES = ("temp", "flag", "tempclim")


def cases():
    roster = pd.read_csv(OLD / "roster.csv", usecols=["j", "trust"]).sort_values("j")
    transfer = reserved(roster.trust)
    assert np.array_equal(roster.j, np.arange(77)) and transfer.sum() == 22
    cols = ["day", "lead", "first", "last", "j", "eligible", "clock_change", "observed"]
    frame = pd.read_parquet(OLD / "inputs/confirm.parquet", columns=cols)
    assert (frame.lead == 1).all()
    g = frame.loc[
        frame.day.between(START, STOP)
        & ~transfer[frame.j]
        & frame.eligible
        & ~frame.clock_change
        & frame.observed.eq(48)
    ].copy()
    assert (g["first"] == g["last"] + 16).all()
    assert g.j.nunique() == 55 and not g.duplicated(["j", "day"]).any()
    assert g.day.min() == START and g.day.max() == STOP
    g["date"] = (g.day - START).dt.days
    g["trust"] = pd.factorize(roster.trust)[0][g.j]
    assert g.trust.nunique() == 14
    with np.load(OLD / "inputs/temperature_confirm_d01.npz") as w:
        assert np.array_equal(w["day"][g.index].astype("datetime64[D]"), g.day.to_numpy())
        assert np.array_equal(w["j"][g.index], g.j) and w["complete"][g.index].all()
    directory = OLD / "forecasts/confirm_d01"
    models = {key: np.load(directory / f"large_c32768_{key}.npy", mmap_mode="r") for key in SOURCES}
    assert all(v.shape == (len(frame), 48, len(LEVELS)) for v in models.values())
    start = int(g["first"].min())
    assert np.all(g["first"] == start + g.date * 48)
    # This array is stored by column. Extract just the development sites and dates.
    with ZipFile(OLD / "panel.npz") as archive, archive.open("y.npy") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        (length, width), col_order, dtype = np.lib.format.read_array_header_1_0(f)
        assert col_order and width == 77 and dtype == np.dtype("float32")
        offset = f.tell()
        for j, site in g.groupby("j", sort=True):
            group = site.sort_values("date")
            f.seek(offset + int(j) * length * dtype.itemsize)
            end = int(group["first"].max()) + 48
            series = np.frombuffer(f.read(end * dtype.itemsize), dtype).astype(float)
            # Fixed scale uses only full historical days before the first issue.
            hist = series[: start - 48].reshape(-1, 48)
            scale = np.nanmean(hist)
            assert np.isfinite(scale) and scale > 0
            y = series[group["first"].to_numpy()[:, None] + np.arange(48)] / scale
            assert np.isfinite(y).all()
            q = {k: v[group.index].astype(float) / scale for k, v in models.items()}
            assert all(
                np.isfinite(v).all() and (np.diff(v, axis=-1) >= 0).all() for v in q.values()
            )
            yield group, y, q, hist / scale


def inverse(q, y):
    """Approximate the PIT by inverting the interpolated central 90% quantile grid."""
    k = (q < y[..., None]).sum(-1, keepdims=True).clip(1, len(LEVELS) - 1)
    lo = np.take_along_axis(q, k - 1, axis=-1)[..., 0]
    hi = np.take_along_axis(q, k, axis=-1)[..., 0]
    t = np.divide(y - lo, hi - lo, out=np.zeros_like(y), where=hi > lo).clip(0, 1)
    return (1 - t) * LEVELS[k[..., 0] - 1] + t * LEVELS[k[..., 0]]


def members(q):
    p = (np.arange(N) + 0.5) / N
    k = np.searchsorted(LEVELS, p).clip(1, len(LEVELS) - 1)
    f = ((p - LEVELS[k - 1]) / (LEVELS[k] - LEVELS[k - 1])).clip(0, 1)
    return ((1 - f) * q[..., k - 1] + f * q[..., k]).transpose(0, 2, 1)


def assign(order, m):
    return np.take_along_axis(m, order.argsort(1, kind="stable").argsort(1), axis=1)


def donors(group):
    day = group.date.to_numpy()
    stop = day.searchsorted(day - 2, side="right")
    rows = stop[:, None] + np.arange(-N, 0)
    assert np.all((rows < 0) | (day[rows.clip(min=0)] <= day[:, None] - 2))
    return rows


def paths(group, y, forecasts, hist):
    rows = donors(group)
    # Fill missing donor positions with pre-period same-slot weekly differences.
    diff = hist[7:] - hist[:-7]
    diff = diff[np.isfinite(diff).all(1)][-N:]
    assert len(diff) == N
    ranks = diff.argsort(0, kind="stable").argsort(0)
    prior = ((ranks + 0.5) / N).clip(0.05, 0.95)
    jitter = np.random.default_rng(413).uniform(-1e-8, 1e-8, rows.shape + (48,))
    full = members(forecasts["temp"])
    for key in SOURCES:
        q = forecasts[key]
        m = members(q)
        center = q[:, None, :, 6]
        pit = np.concatenate([prior, inverse(q, y)])[rows + N]
        x = assign(pit + jitter, m)
        # A stronger shape baseline keeps empirical forecast errors, including the tails.
        errors = np.concatenate([diff, y - center[:, 0]])[rows + N]
        e = center + errors
        yield key + "_pit", x
        yield key + "_residual", e
        if key == "temp":
            full_pit, full_errors = x, e
            yield "temp_error_rank", assign(errors + jitter, full)
            # Use scaled forecast errors without censoring the tails of the PIT.
            width = (q[..., 11] - q[..., 1]).clip(min=1e-6)
            scaled = (y - center[:, 0]) / width
            spread = np.ptp(np.percentile(diff, [10, 90], axis=0), axis=0).clip(min=1e-6)
            adjusted = np.concatenate([diff / spread, scaled])[rows + N]
            yield "temp_scaled_rank", assign(adjusted + jitter, full)
            yield "temp_scaled_residual", center + adjusted * width[:, None]
            yield "temp_half", 0.5 * (x + e)
            yield "temp_project1", e + (x - e).mean(-1, keepdims=True)
            continue
        revised = assign(pit + jitter, full)
        yield key + "_rank", revised
        yield key + "_half", (x + full_pit) * 0.5
        # The constant projection retains the updated total and the prior's increments.
        # The orthogonal complement retains the prior total and updated increments.
        delta = full_pit - x
        mean = delta.mean(-1, keepdims=True)
        yield key + "_level", x + mean
        yield key + "_shape", full_pit - mean
        yield key + "_level_residual", e + (full_errors - e).mean(-1, keepdims=True)
        # Keep temperature levels and restore empirical high-frequency changes.
        for n in (1, 4):
            t = np.arange(48) + 0.5
            basis = np.cos(np.pi * np.arange(n)[:, None] * t / 48)
            basis /= np.linalg.norm(basis, axis=1, keepdims=True)
            yield key + f"_project{n}", e + ((full_pit - e) @ basis.T) @ basis


def crps(x, y):
    """Exact CRPS of a discrete uniform empirical distribution along the member axis."""
    n = x.shape[1]
    weight = (2 * np.arange(n) + 1 - n) / n**2
    return np.abs(x - y[:, None]).mean(1) - np.einsum("ijk,j->ik", np.sort(x, axis=1), weight)


def scores(x, y):
    clipped = x.clip(min=0)
    dx, dy = np.diff(clipped, axis=-1), np.diff(y, axis=-1)

    def summary(z, dz):
        # Total CRPS is divided by 48 as well as by the fixed scale.
        return np.stack([z.mean(-1), z.max(-1), np.abs(dz).max(-1)], axis=-1)

    total, peak, ramp = crps(summary(clipped, dx), summary(y, dy)).T
    return np.stack(
        [crps(clipped, y).mean(1), total, peak, crps(dx, dy).mean(1), ramp, (x < 0).mean((1, 2))],
        axis=-1,
    )


def paired(groups, raw):
    """Paired exponential multiplier intervals, equal site weight in point estimates."""
    names = list(raw[0])
    all_scores = np.stack([np.stack([r[k].mean(0) for k in names]) for r in raw])
    assert np.isfinite(all_scores).all() and (all_scores >= -1e-10).all()
    point = all_scores.mean(0)
    rng = np.random.default_rng(27122026)
    trusts = pd.factorize(np.array([g.trust.iloc[0] for g in groups]))[0]
    draws = 3999
    tw = rng.exponential(size=(draws, trusts.max() + 1))[:, trusts]
    tw /= tw.sum(1, keepdims=True)
    time = rng.exponential(size=(draws, ((STOP - START).days // 14) + 1))
    by_trust = np.einsum("ns,smk->nmk", tw, all_scores)
    by_time, joint = np.zeros_like(by_trust), np.zeros_like(by_trust)
    for i, (g, r) in enumerate(zip(groups, raw, strict=True)):
        block = g.date.to_numpy() // 14
        sums = np.zeros((time.shape[1], len(names), point.shape[1]))
        np.add.at(sums, block, np.stack([r[k] for k in names], axis=1))
        weights = time / (time @ np.bincount(block, minlength=time.shape[1]))[:, None]
        boot = (weights @ sums.reshape(time.shape[1], -1)).reshape(by_trust.shape)
        by_time += boot / len(groups)
        joint += tw[:, i, None, None] * boot
    rows = []
    counts = dict(
        cases=sum(map(len, groups)),
        sites=len(groups),
        trusts=len(np.unique(trusts)),
        dates=len(np.unique(np.concatenate([g.date.to_numpy() for g in groups]))),
        fallback_cases=sum((donors(g)[:, 0] < 0).sum() for g in groups),
    )
    for ref in [
        "temp_pit",
        "temp_residual",
        "temp_error_rank",
        "temp_scaled_rank",
        "temp_scaled_residual",
        "temp_half",
        "temp_project1",
        "flag_pit",
        "tempclim_pit",
        "flag_residual",
        "tempclim_residual",
    ]:
        i = names.index(ref)
        limits = {}
        for label, reps in [("time", by_time), ("trust", by_trust), ("joint", joint)]:
            gains = 100 * (1 - reps[:, :, :-1] / reps[:, i : i + 1, :-1])
            limits[label + "_lo"], limits[label + "_hi"] = np.percentile(gains, [2.5, 97.5], axis=0)
        for j, method in enumerate(names):
            if i == j:
                continue
            for k, metric in enumerate(METRICS):
                rows.append(
                    dict(
                        method=method,
                        reference=ref,
                        metric=metric,
                        score=point[j, k],
                        reference_score=point[i, k],
                        gain_pct=100 * (1 - point[j, k] / point[i, k]),
                        **{a: b[j, k] for a, b in limits.items()},
                        site_wins=(all_scores[:, j, k] < all_scores[:, i, k] - 1e-12).sum(),
                        clipped_fraction=point[j, -1],
                        **counts,
                    )
                )
    return pd.DataFrame(rows)


def main():
    raw, groups = [], []
    for group, y, q, hist in cases():
        groups.append(group)
        raw.append({k: scores(x, y) for k, x in paths(group, y, q, hist)})
    result = paired(groups, raw)
    DEST.mkdir(parents=True, exist_ok=True)
    result.to_csv(DEST / "weather_pilot.csv", index=False, float_format="%.10g")
    print(
        result.loc[result.reference == "temp_pit"]
        .pivot(index="method", columns="metric", values="gain_pct")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
