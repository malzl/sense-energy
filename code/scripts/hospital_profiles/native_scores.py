"""Score 7 masked aggregate heads against direct daily models on common complete days."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import cohort
from native_aggregates import CACHE, DEST, sample
from score import crps13


def collect(stride, c):
    chunks = []
    for start in range(0, len(c), 64):
        with np.load(CACHE / f"step{stride}" / f"{start:06d}.npz") as f:
            np.testing.assert_array_equal(c.iloc[start : start + 64][["last", "j"]], f["keys"])
            if not chunks:
                levels = f["quantiles"]
            np.testing.assert_array_equal(levels, f["quantiles"])
            chunks.append((f["agg"], f["slots"]))
    return levels, np.concatenate([v[0] for v in chunks]), np.concatenate([v[1] for v in chunks])


def metrics(y, q, levels):
    median = q[:, 51]
    score = crps13(y, q, levels)
    assert levels[11] == 0.1 and levels[-12] == 0.9
    return dict(
        crps=score,
        mae=abs(median - y),
        bias=median - y,
        coverage=100 * ((y >= q[:, 11]) & (y <= q[:, -12])),
        width=q[:, -12] - q[:, 11],
    )


def mean_by_site(x, j):
    count = np.bincount(j, minlength=77)
    valid = count > 0
    return np.bincount(j, weights=x, minlength=77)[valid] / count[valid]


def scores(path, stride):
    d, r, y, h, cc = cohort()
    c = sample(stride)
    levels, agg, slots = collect(stride, c)
    with np.load(path) as daily:
        dt = pd.DatetimeIndex(daily["origins"])
        rows = dt.get_indexer(c.issue.dt.normalize())
        assert (rows >= 0).all()
        np.testing.assert_array_equal(daily["issues"][rows], c.issue.to_numpy())
        np.testing.assert_array_equal(daily["levels"], levels)
        np.testing.assert_array_equal(daily["names"], ["maximum", "minimum", "total"])
        direct = daily["raw"][rows, c.j.to_numpy()]
    result = []
    ordering = []
    leadtable = []
    profile = []
    pos = d.get_indexer(c.day)
    for k in range(7):
        idx = pos + k
        j = c.j.to_numpy()
        original = y[idx, :, j]
        valid = np.isfinite(original) & ~cc[idx, None]
        mask = valid.all(1)
        ids = j[mask]
        scale = r.scale_kwh.to_numpy()[ids]
        samples = original[mask]
        pred = slots[:, k * 48 : (k + 1) * 48]
        med = pred[mask, :, 51]
        # A joint daily distribution requires marginal stochastic ordering.
        # This is necessary but does not establish full joint coherence.
        for model, low, total, high in [
            ("native", 2 * agg[mask, k, 2], agg[mask, k, 0], 2 * agg[mask, k, 1]),
            ("daily", direct[mask, 1, k], direct[mask, 2, k], direct[mask, 0, k]),
        ]:
            mean = total / 24
            violation = (low > mean + 1e-6) | (mean > high + 1e-6)
            for name, select in [
                ("median", levels == 0.5),
                ("central", (levels >= 0.05) & (levels <= 0.95)),
                ("all", levels > 0),
            ]:
                fail = violation[:, select].any(1)
                ordering.append(
                    dict(
                        model=model,
                        lead=k + 1,
                        subset=name,
                        levels=select.sum(),
                        days=len(fail),
                        violations=fail.sum(),
                        percent=100 * fail.mean(),
                    )
                )
        for kind, name, unit, mult, fn, code in [
            (0, "maximum", "kW", 2, np.max, 1),
            (1, "minimum", "kW", 2, np.min, 2),
            (2, "total", "kWh", 1, np.sum, 0),
        ]:
            actual = mult * fn(samples, axis=1)
            prior = mult * fn(med, axis=1)
            baseline = direct[mask, kind, k, :]
            values = mult * agg[mask, k, code, :]
            scales = scale * (48 if kind == 2 else 2)
            models = {
                "native": metrics(actual, values, levels),
                "daily": metrics(actual, baseline, levels),
                "profile_medians": dict(mae=abs(prior - actual), bias=prior - actual),
            }
            for model, loss in models.items():
                res = dict(
                    target=name,
                    unit=unit,
                    lead=k + 1,
                    model=model,
                    sites=len(np.unique(ids)),
                    dates=len(np.unique(idx[mask])),
                    days=mask.sum(),
                )
                for key, val in loss.items():
                    res[key] = mean_by_site(val, ids).mean()
                    if key != "coverage":
                        res[key + "_pct"] = mean_by_site(val * 100 / scales, ids).mean()
                result.append(res)
            change = 100 * (models["native"]["crps"] - models["daily"]["crps"]) / scales
            diff = mean_by_site(change, ids)
            trust = r.trust.str.strip().to_numpy()[ids]
            loo = [
                mean_by_site(change[trust != t], ids[trust != t]).mean() for t in np.unique(trust)
            ]
            leadtable.append(
                dict(
                    target=name,
                    lead=k + 1,
                    sites=len(diff),
                    days=len(ids),
                    delta_crps_pct=diff.mean(),
                    native_wins=(diff < 0).sum(),
                    omit_trust_min=min(loo),
                    omit_trust_max=max(loo),
                )
            )
        # Every scorable half-hour in the sampled forecasts, including partial days.
        row, col = np.where(valid)
        scored = metrics(original[valid], pred[valid], levels)
        for t in range(48):
            take = col == t
            site = j[row[take]]
            scales = r.scale_kwh.to_numpy()[site]
            res = dict(
                day=k + 1,
                slot=t,
                elapsed_to_interval_end_h=(16 + k * 48 + t) / 2,
                sites=len(np.unique(site)),
                readings=len(site),
            )
            for key, x in scored.items():
                v = x[take] if key == "coverage" else 100 * x[take] / scales
                res[key] = mean_by_site(v, site).mean()
            profile.append(res)
    for name, data in [
        ("daily_targets", result),
        ("ordering", ordering),
        ("paired", leadtable),
        ("profile_leads", profile),
    ]:
        pd.DataFrame(data).to_csv(DEST / f"{name}.csv", index=False, float_format="%.9g")
    print(
        pd.DataFrame(result)
        .query("lead in [1,7]")[
            ["target", "lead", "model", "days", "crps_pct", "mae_pct", "coverage"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("daily", type=Path)
    cli.add_argument("--stride", type=int, default=8)
    args = cli.parse_args()
    scores(args.daily, args.stride)
