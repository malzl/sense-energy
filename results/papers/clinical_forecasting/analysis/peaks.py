"""Forecast the daily maximum from half-hourly quantiles on the same eligible days.

Use only the last 28 complete test dates that ended before the forecast time.
The 48 marginals in each model are held fixed across the two assumptions on ranks.
"""

import sys

import numpy as np
import pandas as pd
from common_paper import OUT, D
from score import crps13

sys.path.insert(0, str(OUT / "hierarchy"))
from _paths import TAU, interpolate  # noqa: E402

models = {
    "weekly": "weekly_analogue",
    "trees": "lgb_long",
    "trees_temp": "lgb_long_temp",
    "trees_typical": "lgb_long_tempclim",
    "history": "large_c32768_none",
    "calendar": "large_c32768_flag",
    "typical": "large_c32768_tempclim",
    "temperature": "large_c32768_temp",
}
N = 28
stats = ["crps", "coverage", "width", "bias", "crps_kwh"]


def score(y, q, s):
    x = y.ravel()
    assert q.shape == (len(x), 1, 13)
    q = q[:, 0, :]
    raw = crps13(x, q, TAU)
    cover = (q[:, 1] <= x) & (x <= q[:, -2])
    return np.column_stack(
        (100 * raw / s, 100 * cover, 100 * (q[:, -2] - q[:, 1]) / s, 100 * (q[:, 6] - x) / s, raw)
    )


def main():
    c = pd.read_parquet(D / "cases/d01.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    y = np.load(D / "panel.npz")["y"][t, c.j.to_numpy()[:, None]].astype(float)
    r = pd.read_csv(D / "roster.csv").sort_values("j")
    levels = (np.arange(N) + 0.5) / N
    load = {m: np.load(D / f"forecasts/d01/{f}.npy", mmap_mode="r") for m, f in models.items()}
    curves = {}
    for j in r.j:
        s = r.scale_kwh.to_numpy()[j]
        g = c[c.j.eq(j) & ~c.clock_change & c.observed.eq(48)].sort_values("day")
        yj = y[g.index]
        assert np.isfinite(yj).all()
        d = (g.day - pd.Timestamp("2025-06-01")).dt.days.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        take = np.flatnonzero(end >= N)
        donors = end[take, None] + np.arange(-N, 0)
        assert np.all(
            g.day.to_numpy()[donors] + np.timedelta64(1, "D") <= g.issue.to_numpy()[take, None]
        )
        truth = yj[take].max(axis=1, keepdims=True)
        for label, arr in load.items():
            q = np.maximum(0, arr[g.index].astype(float))
            res = (yj - q[..., 6]) / np.maximum(0.01 * s, q[..., 11] - q[..., 1])
            rank = res[donors].transpose(0, 2, 1).argsort(axis=-1, kind="stable").argsort(axis=-1)
            marginals = interpolate(levels, TAU, q[take])
            scenarios = np.take_along_axis(marginals, rank, axis=-1)
            aligned = interpolate(TAU, levels, marginals.max(axis=1))
            quantiles = interpolate(TAU, levels, np.sort(scenarios.max(axis=1), axis=-1))
            for method, peak in [
                ("common", q[take].max(axis=1)),
                ("common28", aligned),
                ("historical", quantiles),
            ]:
                z = score(truth, peak[:, None, :], s)
                if (label, method) not in curves:
                    curves[label, method] = np.full((342, len(r), len(stats)), np.nan)
                curves[label, method][d[take], j] = z
    keep = np.isfinite(curves["calendar", "historical"][..., 0])
    rows, pairs = [], []
    nb = 25
    boot = np.random.default_rng(413).multinomial(nb, np.full(nb, 1 / nb), 3999)[
        :, np.arange(342) // 14
    ]
    nn = boot @ keep
    valid = np.all(nn > 0, axis=1)

    def summary(v):
        assert np.array_equal(np.isfinite(v), keep)
        x = np.nanmean(v, axis=0)
        lo, hi = np.quantile(((boot @ np.nan_to_num(v))[valid] / nn[valid]).mean(1), [0.025, 0.975])
        return x.mean(), lo, hi

    info = dict(
        site_days=keep.sum(), sites=keep.any(0).sum(), days=keep.any(1).sum(), draws=valid.sum()
    )
    print(info)
    for (m, method), values in curves.items():
        row = dict(model=m, method=method, **info)
        for k, name in enumerate(stats):
            row[name], row[name + "_lo"], row[name + "_hi"] = summary(values[..., k])
        rows.append(row)
    for a, b in (
        [
            (("temperature", "historical"), (base, "historical"))
            for base in ["calendar", "typical", "trees_temp"]
        ]
        + [((m, "historical"), (m, "common")) for m in models]
        + [
            (("temperature", "historical"), ("temperature", "common28")),
            (("trees_temp", "historical"), ("trees_typical", "historical")),
            (("trees_temp", "historical"), ("trees", "historical")),
        ]
    ):
        for k in [0, 1]:
            v = curves[a][..., k] - curves[b][..., k]
            mean, lo, hi = summary(v)
            pairs.append(
                dict(
                    metric=stats[k],
                    forecast=a[0],
                    method=a[1],
                    reference=b[0],
                    reference_method=b[1],
                    change=mean,
                    lo=lo,
                    hi=hi,
                )
            )
    for label, tab in [("site_peaks", rows), ("peak_pairs", pairs)]:
        df = pd.DataFrame(tab)
        df.to_csv(OUT / "analysis" / f"{label}.csv", index=False, float_format="%.8f")
        print(
            df[
                [
                    k
                    for k in df
                    if k
                    in [
                        "model",
                        "method",
                        "crps",
                        "coverage",
                        "width",
                        "bias",
                        "reference",
                        "forecast",
                        "change",
                        "lo",
                        "hi",
                        "metric",
                    ]
                ]
            ]
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
