"""Reproduce the published daily peak benchmark and evaluate direct alternatives."""

import numpy as np
import pandas as pd
from common_direct import HERE, PAPER, TAU, V2, interpolate, panel, score

N = 28
GRID = (np.arange(N) + 0.5) / N
METRICS = ("crps", "coverage", "width", "bias", "crps_kwh")
FITS = {
    "historical": "large_c32768_temp",
    "historical_meter": "large_c32768_none",
    "historical_refit": "lgb_long_temp_refit",
    "historical_static": "lgb_long_temp",
}


def reconstruction(test, sub, y, scale):
    result = {}
    for k, model in FITS.items():
        data = np.load(V2 / f"forecasts/d01/{model}.npy", mmap_mode="r")
        vals = np.full((len(test), len(TAU)), np.nan)
        for j, s in enumerate(scale):
            g = test[test.j.eq(j) & ~test.clock_change & test.observed.eq(48)].sort_values("d")
            end = np.searchsorted(g.d, g.d - 2, side="right")
            take = np.flatnonzero(end >= N)
            idx = g.index[take]
            earlier = end[take, None] + np.arange(-N, 0)
            assert np.all(g.d.to_numpy()[earlier] <= g.d.to_numpy()[take, None] - 2)
            q = data[g.index].astype(float)
            e = (y[g.index] - q[..., 6]) / np.maximum(0.01 * s, q[..., 11] - q[..., 1])
            rank = e[earlier].transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)
            draws = np.take_along_axis(interpolate(GRID, TAU, q[take]), rank, axis=-1)
            vals[idx] = interpolate(TAU, GRID, np.sort(draws.max(axis=1), axis=1))
        assert np.array_equal(np.flatnonzero(np.isfinite(vals[:, 0])), sub.index)
        result[k] = vals[sub.index]
    return result


def estimate(stats, ref, mask, n, seed=413):
    blocks = int(np.ceil(len(mask) / n))
    daily = np.arange(len(mask)) // n
    draw = np.random.default_rng(seed).multinomial(blocks, np.full(blocks, 1 / blocks), 3999)
    weights = draw[:, daily]
    counts = weights @ mask.astype(float)
    ok = (counts > 0).all(1)

    def summary(values):
        assert np.array_equal(np.isfinite(values), mask)
        bysite = np.nanmean(values, axis=0)
        reps = ((weights @ np.nan_to_num(values))[ok] / counts[ok]).mean(axis=1)
        return bysite.mean(), reps

    info = dict(
        site_days=mask.sum(), days=mask.any(1).sum(), sites=mask.any(0).sum(), draws=ok.sum()
    )
    rows, pairs = [], []
    # All methods share draws. Differences between paired bootstrap means are
    # equal to bootstrap means of the paired differences.
    bootstrap = {}
    for name, z in stats.items():
        bootstrap[name] = [summary(z[..., i]) for i in range(len(METRICS) if n == 14 else 2)]
    for name, z in stats.items():
        if n == 14:
            row = dict(model=name, **info)
            for i, k in enumerate(METRICS):
                m, reps = bootstrap[name][i]
                lo, hi = np.quantile(reps, [0.025, 0.975])
                row.update({k: m, k + "_lo": lo, k + "_hi": hi})
            rows.append(row)
        for reference in ref:
            if name == reference:
                continue
            for i, k in enumerate(METRICS[:2]):
                diff = z[..., i] - stats[reference][..., i]
                current, reps = bootstrap[name][i]
                base, base_reps = bootstrap[reference][i]
                change = current - base
                lo, hi = np.quantile(reps - base_reps, [0.025, 0.975])
                pairs.append(
                    dict(
                        method=name,
                        reference=reference,
                        metric=k,
                        block=n,
                        change=change,
                        lo=lo,
                        hi=hi,
                        sites_lower=(np.nanmean(diff, axis=0) < 0).sum(),
                        **info,
                    )
                )
            current, reps = bootstrap[name][0]
            base, base_reps = bootstrap[reference][0]
            lo, hi = np.quantile(100 * (reps / base_reps - 1), [0.025, 0.975])
            diff = z[..., 0] - stats[reference][..., 0]
            pairs.append(
                dict(
                    method=name,
                    reference=reference,
                    metric="relative_crps_percent",
                    block=n,
                    change=100 * (current / base - 1),
                    lo=lo,
                    hi=hi,
                    sites_lower=(np.nanmean(diff, axis=0) < 0).sum(),
                    **info,
                )
            )
    return rows, pairs


def report(sub, peaks, scales, qs, suffix=""):
    assert np.isfinite(peaks).all()
    mask = np.zeros((342, 77), bool)
    ids = (sub.slotday.to_numpy(), sub.j.to_numpy())
    mask[ids] = True
    assert mask.sum() == len(sub) and mask.any(0).all()
    stats = {}
    for name, q in qs.items():
        assert q.shape == (len(peaks), len(TAU)) and np.isfinite(q).all()
        a = np.full((342, 77, len(METRICS)), np.nan)
        a[ids] = score(peaks[:, None], q[:, None, :], scales)
        stats[name] = a
    rows, pairs = [], []
    refs = list(qs)
    for n in (14, 7, 28):
        a, b = estimate(stats, refs, mask, n)
        rows += a
        pairs += b
    bench = pd.DataFrame(rows)
    comp = pd.DataFrame(pairs)
    if suffix == "":
        orig = (
            pd.read_csv(PAPER / "robustness/dependence/scores.csv")
            .query("method=='historical'")
            .iloc[0]
        )
        for k in ["crps", "crps_lo", "crps_hi", "coverage", "bias", "width", "crps_kwh"]:
            assert abs(bench.iloc[0][k] - orig[k]) < 1e-7
        old = (
            pd.read_csv(PAPER / "robustness/refit_peaks/analysis/site_peaks.csv")
            .query("model=='trees_temp' & method=='historical'")
            .iloc[0]
        )
        assert abs(bench.iloc[2].crps - old.crps) < 1e-7
        static = (
            pd.read_csv(PAPER / "analysis/site_peaks.csv")
            .query("model=='trees_temp' & method=='historical'")
            .iloc[0]
        )
        assert abs(bench.set_index("model").loc["historical_static", "crps"] - static.crps) < 1e-7
    # Report differences by service and permit checks of individual site influence.
    roster = pd.read_csv(V2 / "roster.csv").sort_values("j")
    assert np.array_equal(roster.j, range(77))
    service = np.select(
        [roster.acute.astype(bool), roster.inpatient.astype(bool)],
        ["acute", "other_inpatient"],
        default="other_clinical",
    )
    assert sorted(np.unique(service, return_counts=True)[1]) == [11, 26, 40]
    sites = []
    for name, z in stats.items():
        frame = pd.DataFrame(np.nanmean(z, axis=0), columns=METRICS)
        frame["model"] = name
        frame["j"] = roster.j.to_numpy()
        frame["service"] = service
        frame["days"] = mask.sum(0)
        sites.append(frame)
    bysite = pd.concat(sites, ignore_index=True)
    bysite.to_csv(HERE / f"sites{suffix}.csv", index=False, float_format="%.8f")
    group = bysite.groupby(["service", "model"])
    table = group[list(METRICS)].mean()
    table["sites"] = group.size()
    table["site_days"] = group.days.sum()
    table.to_csv(HERE / f"services{suffix}.csv", float_format="%.8f")
    bench.to_csv(HERE / f"scores{suffix}.csv", index=False, float_format="%.8f")
    comp.to_csv(HERE / f"pairs{suffix}.csv", index=False, float_format="%.8f")
    print(
        bench[["model", "site_days", "crps", "coverage", "bias", "width"]]
        .round(4)
        .to_string(index=False)
    )
    print(
        comp.query("block==14 & metric=='crps' & reference=='historical'")[
            ["method", "change", "lo", "hi", "sites_lower"]
        ]
        .round(4)
        .to_string(index=False)
    )


def main():
    _, test, sub = panel()
    with np.load(V2 / "panel.npz") as z:
        y = z["y"][
            test["first"].to_numpy()[:, None] + np.arange(48), test.j.to_numpy()[:, None]
        ].astype(float)
    peaks = y[sub.index].max(1)
    scale = pd.read_csv(V2 / "roster.csv").sort_values("j").scale_kwh.to_numpy()
    scales = scale[sub.j]
    src = HERE / "reconstruction.npz"
    qs = {}
    if src.exists():
        with np.load(src) as z:
            assert np.array_equal(z["case_index"], sub.index)
            if all(k in z.files for k in FITS):
                qs = {k: z[k] for k in FITS}
    if not qs:
        qs = reconstruction(test, sub, y, scale)
        np.savez(src, case_index=sub.index.to_numpy(), **qs)
    refit = list(sorted(HERE.glob("refit_block_*.npz")))
    if (
        len(refit) == len(np.unique(sub.slotday // 28))
        and (HERE / "direct_lightgbm_refit.npz").exists()
    ):
        # Check the final refits against the separate files for each calendar block.
        byblock = np.full((len(test), len(TAU)), np.nan)
        for part in refit:
            with np.load(part) as z:
                assert np.array_equal(z["levels"], TAU)
                ix = z["case_index"]
                assert np.isnan(byblock[ix]).all()
                byblock[ix] = z["quantiles"]
        assert np.isfinite(byblock[sub.index]).all()
        with np.load(HERE / "direct_lightgbm_refit.npz") as z:
            np.testing.assert_allclose(z["quantiles"], byblock[sub.index], atol=1.0e-6, rtol=1.0e-6)
        np.savez(
            HERE / "parallel_refits.npz",
            case_index=sub.index.to_numpy(),
            levels=TAU,
            quantiles=byblock[sub.index],
        )
    for name in ("direct_lightgbm", "direct_lightgbm_refit"):
        path = HERE / (name + ".npz")
        if not path.exists():
            continue
        with np.load(path) as z:
            assert np.array_equal(z["case_index"], sub.index) and np.array_equal(z["levels"], TAU)
            qs[name] = z["quantiles"]
    chrono = np.full((len(test), 13), np.nan)
    for path in sorted(HERE.glob("chronos_112_*_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as z:
            assert np.array_equal(z["levels"], TAU)
            ix = z["case_index"]
            assert np.isnan(chrono[ix]).all()
            chrono[ix] = z["quantiles"]
    fresh = chrono[sub.index]
    mask = np.isfinite(fresh).all(1)
    print("Chronos daily availability:", mask.sum(), len(mask), flush=True)
    if mask.all():
        qs["chronos_daily"] = fresh
    elif mask.sum() >= 1000:
        partial = {k: v[mask] for k, v in qs.items()}
        partial["chronos_daily"] = fresh[mask]
        report(sub[mask], peaks[mask], scales[mask], partial, "_interim")
    longsrc = HERE / "chronos_728_0_16.npz"
    if longsrc.exists():
        with np.load(longsrc) as z:
            assert np.array_equal(z["levels"], TAU)
            ix = z["case_index"]
            print("Chronos 728 days availability:", len(ix), 16 * 77, flush=True)
            if len(ix) == 16 * 77:
                assert np.isin(ix, sub.index).all()
                assert np.all(test.loc[ix].groupby("j").size() == 16)
                m = sub.index.isin(ix)
                long = np.full_like(chrono, np.nan)
                long[ix] = z["quantiles"]
                matched = {k: v[m] for k, v in qs.items()}
                matched["chronos_daily"] = fresh[m]
                matched["chronos_daily_728"] = long[sub.index[m]]
                np.savez(
                    HERE / "forecasts_history.npz",
                    case_index=sub.index[m].to_numpy(),
                    levels=TAU,
                    **matched,
                )
                report(sub[m], peaks[m], scales[m], matched, "_history")
    tmp = HERE / "forecasts.tmp.npz"
    np.savez(tmp, case_index=sub.index.to_numpy(), levels=TAU, **qs)
    tmp.replace(HERE / "forecasts.npz")
    report(sub, peaks, scales, qs)


if __name__ == "__main__":
    main()
