"""Development only. Fixed trust portfolios in physical units, then normalized CRPS.

Shuffle whole daily paths across sites to break spatial dependence while
preserving the marginal ensemble at every site and its temporal coupling.
Only aggregate diagnostics are written. No dates after the development end
or held-out SENSE sites enter this pilot.
"""

from __future__ import annotations

from zipfile import ZipFile

import numpy as np
import pandas as pd
from experiments import CLOCK, OUT, block_weights, member_crps
from headroom import base
from split import OLD, reserved
from weather_pilot import START, STOP, N, members

REPEATS = 16
METRICS = ("mean", "peak", "ramp")


def summarize(x):
    return np.stack([x.mean(-1), x.max(-1), abs(np.diff(x, axis=-1)).max(-1)], axis=-1)


def sense():
    roster = pd.read_csv(OLD / "roster.csv", usecols=["j", "trust"]).sort_values("j")
    include = ~reserved(roster.trust)
    ids = roster.j.to_numpy()[include]
    groups = pd.factorize(roster.trust[include])[0]
    assert len(ids) == 55 and len(set(groups)) == 14
    cols = ["day", "lead", "first", "last", "j", "eligible", "clock_change", "observed"]
    frame = pd.read_parquet(OLD / "inputs/confirm.parquet", columns=cols)
    ok = frame.loc[
        frame.day.between(START, STOP)
        & include[frame.j]
        & frame.eligible
        & ~frame.clock_change
        & frame.observed.eq(48)
    ]
    assert (ok.lead == 1).all() and (ok["first"] == ok["last"] + 16).all()
    assert not ok.duplicated(["day", "j"]).any() and ok.j.nunique() == len(ids)
    days = pd.date_range(START, STOP)
    row, col = days.get_indexer(ok.day), pd.Index(ids).get_indexer(ok.j)
    start = int(ok["first"].min())
    assert np.array_equal(ok["first"], start + row * 48)
    end = start + len(days) * 48
    with ZipFile(OLD / "panel.npz") as archive, archive.open("y.npy") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        (length, width), col_order, dtype = np.lib.format.read_array_header_1_0(f)
        assert col_order and width == 77 and dtype == np.dtype("float32")
        offset = f.tell()
        data = np.empty((end // 48, len(ids), 48))
        for i, j in enumerate(ids):
            f.seek(offset + int(j) * length * dtype.itemsize)
            data[:, i] = np.frombuffer(f.read(end * dtype.itemsize), dtype).reshape(-1, 48)
    hist = data[: start // 48 - 1].copy()
    before = pd.date_range(end=START - np.timedelta64(2, "D"), periods=len(hist), freq="D")
    hist[before.isin(pd.to_datetime(CLOCK))] = np.nan
    y = np.full((len(days), len(ids), 48), np.nan)
    y[row, col] = data[start // 48 + row, col]
    assert np.isfinite(y[row, col]).all()
    centers, quantiles = {}, {}
    with np.load(OLD / "inputs/temperature_confirm_d01.npz") as weather:
        assert weather["complete"][ok.index].all()
        assert np.array_equal(weather["j"][ok.index], ok.j)
        assert np.array_equal(weather["day"][ok.index].astype("datetime64[D]"), ok.day.to_numpy())
    for model in ["temp", "flag"]:
        path = OLD / "forecasts/confirm_d01" / f"large_c32768_{model}.npy"
        q = np.load(path, mmap_mode="r")[ok.index].astype(float)
        assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
        centers[model] = np.full_like(y, np.nan)
        centers[model][row, col] = q[..., 6]
        quantiles[model] = np.full((*y.shape[:2], N, 48), np.nan)
        quantiles[model][row, col] = members(q)
    return hist, y, groups, centers, quantiles


def public():
    # Synthetic portfolios of eight Portuguese customers in frozen hash order.
    from uci import load

    dates, data, _, active, first = load(final=False)
    assert dates[-1] == pd.Timestamp("2013-12-30") and data.shape[1] == 64
    start = dates.get_loc(first)
    y = np.full_like(data[start:], np.nan)
    fc = np.full_like(y, np.nan)
    for j in range(data.shape[1]):
        d, _, _, center = base(dates, data[:, j], active, first)
        scale = np.nanmean(data[start - 365 : start - 1, j])
        y[d - start, j] = data[d, j]
        fc[d - start, j] = center[d, :48] * scale
    return data[: start - 1], y, np.arange(64) // 8, {"ridge": fc}, {}


def correlations(source, y, groups, centers):
    """Pairwise complete days, with equal weights for each distinct site pair."""
    rows = []
    for metric, ix in [("peak", 1), ("ramp", 2)]:
        actual = summarize(y)[..., ix]
        series = {"actual": actual}
        for name, c in centers.items():
            series[name + "_error"] = actual - summarize(c)[..., ix]
        for name, z in series.items():
            for kind in ("pearson", "spearman"):
                corr = pd.DataFrame(z).corr(method=kind, min_periods=30).to_numpy()
                i, j = np.triu_indices(len(groups), 1)
                for same in (True, False):
                    use = ((groups[i] == groups[j]) == same) & np.isfinite(corr[i, j])
                    pair = corr[i[use], j[use]]
                    values = pd.Series(pair).groupby(groups[i[use]]).mean()
                    rows.append(
                        dict(
                            source=source,
                            metric=metric,
                            series=name,
                            type=kind,
                            within=same,
                            pairs=len(pair),
                            mean=pair.mean(),
                            median=np.median(pair),
                            equal_group=values.mean() if same else np.nan,
                        )
                    )
    return rows


def direct_calibration(day, center, truth, anchor):
    """Online direct regression of aggregate targets on the median forecast paths.

    Start from the uncorrected summary of the aggregate forecast. Regress
    its errors on aggregate shape, site summaries and a constant using
    earlier completed cases. Refit at every origin after 28 cases.
    """
    path = center.sum(1)
    shape = path.reshape(len(day), 6, 8).mean(2)
    features = np.column_stack([anchor, shape, summarize(center).sum(1)])
    result = anchor.copy()
    errors = truth - anchor
    for i, stop in enumerate(day.searchsorted(day - 1)):
        if stop < N:
            continue
        x, y = features[:stop], errors[:stop]
        avg, std = x.mean(axis=0), np.maximum(x.std(axis=0), 0.005)
        z = (x - avg) / std
        beta = np.linalg.solve(z.T @ z + 0.15 * len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
        result[i] += y.mean(0) + (features[i] - avg) / std @ beta
    return result


def trust(y, hist, centers, marginals, rng):
    # Fixed members, common completed target days. Sum physical units first.
    day = np.flatnonzero(np.isfinite(y).all((1, 2)))
    scale = np.nanmean(hist, axis=(0, 2)).sum()
    assert np.isfinite(scale) and scale > 0
    y = y[day] / scale
    hist = hist / scale
    truth = summarize(y.sum(1))
    ok = np.isfinite(hist).all((1, 2))
    valid = np.flatnonzero(ok[7:] & ok[:-7]) + 7
    assert len(valid) >= N
    recent = valid[-N:]
    prior = hist[recent] - hist[recent - 7]
    summary_prior = summarize(hist[recent].sum(1)) - summarize(hist[recent - 7].sum(1))
    count = day.searchsorted(day - 1)
    assert np.all(np.diff(day) > 0) and count[-1] >= N
    idx = count[:, None] + np.arange(-N, 0)
    assert np.all((idx < 0) | (day[idx.clip(min=0)] <= day[:, None] - 2))
    orders = rng.random((REPEATS, len(day), y.shape[1], N)).argsort(axis=-1)
    jitter = rng.uniform(-1e-10, 1e-10, (len(day), y.shape[1], N, 48))
    scores = {}

    def add(name, x):
        x = x.clip(min=0)
        sync = summarize(x.sum(1))
        scores[name + "_sync"] = member_crps(sync, truth)
        if x.shape[1] == 1:
            for method in ["align", "shuffle", "product"]:
                scores[name + "_" + method] = scores[name + "_sync"]
            return
        # Maximal positive association in site peak ranks.
        order = x.max(-1).argsort(axis=2)
        aligned = np.take_along_axis(x, order[..., None], axis=2)
        scores[name + "_align"] = member_crps(summarize(aligned.sum(1)), truth)
        shuffle = []
        for perm in orders:
            total = np.zeros_like(x[:, 0])
            for s in range(x.shape[1]):
                total += x[np.arange(len(day))[:, None], s, perm[:, s]]
            shuffle.append(summarize(total))
        # One matched-size ensemble per permutation, then the much larger
        # mixture to assess Monte Carlo effects under approximate independence.
        scores[name + "_shuffle"] = np.mean([member_crps(z, truth) for z in shuffle], 0)
        scores[name + "_product"] = member_crps(np.concatenate(shuffle, axis=1), truth)

    for name, c in centers.items():
        center = c[day] / scale
        residuals = np.concatenate([prior, y - center])[idx + N].transpose(0, 2, 1, 3)
        add(name + "_error", center[:, :, None, :] + residuals)
        if name in marginals:
            draws = marginals[name][day] / scale
            ranks = (residuals + jitter).argsort(axis=2).argsort(axis=2)
            add(name + "_rank", np.take_along_axis(draws, ranks, axis=2))
        anchor = summarize(center.sum(1))
        calibrated = direct_calibration(day, center, truth, anchor)
        for kind, location in [("_direct", anchor), ("_calibrated", calibrated)]:
            errors = np.concatenate([summary_prior, truth - location])[idx + N]
            scores[name + kind] = member_crps((location[:, None] + errors).clip(min=0), truth)

    def select(mask):
        details = dict(
            sites=y.shape[1],
            warmup=(count[mask] < N).sum(),
            coincidence=np.mean(truth[mask, 1] / y[mask].max(-1).sum(1)),
            largest_share=np.nanmean(hist, axis=(0, 2)).max(),
        )
        return day[mask], {k: v[mask] for k, v in scores.items()}, details

    return select(count >= 0), select(count >= N)


def compare(source, scope, raw):
    labels = list(raw[0][1])
    day = np.concatenate([item[0] for item in raw])
    group = np.repeat(np.arange(len(raw)), [len(item[0]) for item in raw])
    scores = np.concatenate([np.stack([item[1][k] for k in labels], 1) for item in raw])
    assert np.isfinite(scores).all()
    point = np.stack([scores[group == j].mean(0) for j in range(len(raw))])
    mean = point.mean(0)
    u, v, b = block_weights(day, group, group, draws=3999, block=14)
    draws = np.zeros((len(u), *mean.shape))
    time = np.zeros_like(draws)
    for j in range(len(raw)):
        block = b[group == j]
        sums = np.zeros((v.shape[1], *mean.shape))
        np.add.at(sums, block, scores[group == j])
        ws = v / (v @ np.bincount(block, minlength=v.shape[1]))[:, None]
        boot = (ws @ sums.reshape(len(sums), -1)).reshape(draws.shape)
        draws += boot * u[:, j, None, None]
        time += boot / len(raw)
    space = (u @ point.reshape(len(point), -1)).reshape(draws.shape)
    detail = pd.DataFrame([item[2] for item in raw])
    rows = []
    for i, method in enumerate(labels):
        for j, ref in enumerate(labels):
            if i == j or not (method.endswith("_sync") or method.endswith("_direct")):
                continue
            if ref.split("_")[0] != method.split("_")[0] and ref.replace("flag", "temp") != method:
                continue
            ratio = 100 * (1 - mean[i] / mean[j])
            limits = {}
            for key, reps in [("joint", draws), ("time", time), ("group", space)]:
                limits[key + "_lo"], limits[key + "_hi"] = np.percentile(
                    100 * (1 - reps[:, i] / reps[:, j]), [2.5, 97.5], axis=0
                )
            for k, metric in enumerate(METRICS):
                rows.append(
                    dict(
                        source=source,
                        scope=scope,
                        method=method,
                        ref=ref,
                        metric=metric,
                        score=mean[i, k],
                        reference_score=mean[j, k],
                        gain_pct=ratio[k],
                        **{a: v[k] for a, v in limits.items()},
                        wins=(point[:, i, k] < point[:, j, k] - 1e-12).sum(),
                        groups=len(raw),
                        cases=len(day),
                        dates=len(np.unique(day)),
                        sites=detail.sites.sum(),
                        fallback=detail.warmup.sum(),
                        coincidence=detail.coincidence.mean(),
                        largest_share=detail.largest_share.mean(),
                    )
                )
    return rows


def pilot(source, inputs):
    hist, y, groups, centers, marginals = inputs
    corr = correlations(source, y, groups, centers)
    rng = np.random.default_rng(20261218)
    results = []
    for g in np.unique(groups):
        keep = groups == g
        c = {k: v[:, keep] for k, v in centers.items()}
        m = {k: v[:, keep] for k, v in marginals.items()}
        results.append(trust(y[:, keep], hist[:, keep], c, m, rng))
    multi = [r for r, _ in results if r[2]["sites"] > 1]
    rows = compare(source, "multiple", multi)
    mature = [r for _, r in results if r[2]["sites"] > 1]
    rows.extend(compare(source, "multiple_after28", mature))
    if len(multi) < len(results):
        rows.extend(compare(source, "all", [r for r, _ in results]))
    return rows, corr


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, corr = [], []
    for name, loader in [("sense", sense), ("uci", public)]:
        r, c = pilot(name, loader())
        rows.extend(r)
        corr.extend(c)
        scores = pd.DataFrame(rows)
        metrics = pd.DataFrame(corr)
        scores.to_csv(OUT / "hierarchy.csv", index=False)
        metrics.to_csv(OUT / "hierarchy_correlations.csv", index=False)
        print(name, len(r), "score comparisons", len(c), "correlations", flush=True)


if __name__ == "__main__":
    main()
