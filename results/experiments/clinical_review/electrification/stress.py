"""Stress tests for storage, the electric load from heating, and CHP schedules."""

import numpy as np
import pandas as pd
from heat_profiles import DATA, temperatures
from scenarios import HERE, B, F, H, filling, heat, peak_limits, storage_peak
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack


def verify():
    # Compare both analytic calculations to independent linear programmes.
    rng = np.random.default_rng(42)
    errs = []
    for n in [12, 48, 192]:
        for _ in range(10):
            x = rng.random(n) * 10
            h = rng.random(n) * 12
            cop = 1 + rng.random(n) * 3
            cap = rng.uniform(0, 3)
            identity = eye(n)
            A = hstack((identity, -np.ones((n, 1))))
            g = rng.uniform(0, 5 * n)
            # CHP nameplate 10. Unobserved imports impose no constraint on the peak.
            ok = rng.random(n) > 0.1
            r = linprog(
                np.r_[np.zeros(n), 1],
                A_ub=A.tocsr()[ok],
                b_ub=-x[ok],
                A_eq=np.r_[np.ones(n), 0][None, :],
                b_eq=[2 * g],
                bounds=[(0, 10)] * n + [(0, None)],
                method="highs",
            )
            a, b = peak_limits(np.where(ok, x, np.nan), 10, g)
            assert r.success
            errs.append(abs(a - r.fun))
            # Variables are production, end-of-period state of charge and the peak.
            lag = identity.tocsr()[np.roll(np.arange(n), 1)]
            r = linprog(
                np.r_[np.zeros(2 * n), 1],
                A_ub=hstack((identity.multiply(1 / cop), csr_matrix((n, n)), -np.ones((n, 1)))),
                b_ub=-x,
                A_eq=hstack((0.5 * identity, lag - identity, np.zeros((n, 1)))),
                b_eq=0.5 * h,
                bounds=[(0, h.max())] * n + [(0, cap * h.max())] * n + [(0, None)],
                method="highs",
            )
            assert r.success
            errs.append(abs(storage_peak(x, h, cop, cap) - r.fun))
    print("LP tests", len(errs), "max error kW", max(errs))
    assert max(errs) < 1e-5


def gas_models(wall, ts, roster):
    meters = DATA / "processed/gas/meter"
    ids = pd.read_parquet(meters / "series_index.parquet").set_index("series_id")
    g = pd.read_parquet(meters / "wide_raw.parquet")
    assert (wall == g.index.tz_localize(None)).all()
    dates = wall[::48]
    results = []
    for label, row in roster.iterrows():
        if row.site not in ts:
            continue
        x = g.loc[:, ids.site_code.reindex(g.columns) == row.site]
        tr = (wall >= "2023-06") & (wall < "2024-06")
        if x.empty or x[tr].sum().max() <= 0:
            continue
        # Select the largest stream using June 2023 to May 2024 alone.
        meter = x[tr].sum().idxmax()
        v = 2 * x[meter].to_numpy(float).reshape(-1, 48).mean(axis=1)
        h = np.maximum(B - ts[row.site], 0).reshape(-1, 48).mean(axis=1)
        train = tr[::48] & np.isfinite(v)
        test = (dates >= "2024-06") & np.isfinite(v)
        if train.sum() < 150 or test.sum() < 45:
            continue
        b, a = np.polyfit(h[train], v[train], 1)
        pred = a + b * h[test]
        results.append(
            dict(
                label=label,
                train_days=train.sum(),
                test_days=test.sum(),
                share_largest=x[tr][meter].sum() / x[tr].sum().sum(),
                slope=b,
                intercept=a,
                test_r2=1 - ((v[test] - pred) ** 2).sum() / ((v[test] - v[test].mean()) ** 2).sum(),
                max_ratio=pred.max() / v[test].max(),
            )
        )
    return pd.DataFrame(results)


def main():
    verify()
    sample = pd.read_csv(HERE / "matched.csv")
    a = np.load(H / "panel.npz")
    r = pd.read_csv(H / "roster.csv").sort_values("j")
    r = r[r.acute].copy()
    r.index = [f"H{j:02d}" for j in range(1, len(r) + 1)]
    r = r.loc[sample.label.unique()]
    wall = pd.to_datetime(a["wall"], unit="ns")
    ts = temperatures(r.site, a["utc"])
    fit = gas_models(wall, ts, r)
    fit.to_csv(HERE / "matched_gas.csv", index=False)
    print(fit.round(3).to_string(index=False))
    stress = []
    check = []
    duration = []
    for z in sample.itertuples():
        site = r.loc[z.label]
        year = z.year
        select = (wall >= f"{year}-04") & (wall < f"{year + 1}-04")
        T = ts[site.site][select]
        x = a["y"][select, site.j].astype(float) * 2
        k = z.cap_kva
        # Heat load if the full useful heat proxy has a weather-dependent shape.
        q, cop = heat(T, None, z.heat_GWh * 1.0e6, 0, eff=1, f=1)
        unit = q / cop
        assert np.isclose(q.sum() / 2, z.heat_GWh * 1.0e6)
        gen = z.mean_chp_kw
        attr = dict(year=year, label=z.label)
        if z.label in fit.label.to_numpy():
            # Assume changes in measured gas with temperature all arise from boilers.
            # CHP dispatch could also respond. This is a separate sensitivity.
            beta = fit[fit.label == z.label].slope.iloc[0]
            m = 0.85 * beta * np.maximum(B - T, 0)
            x1 = x + m / cop
            check.append(
                dict(
                    **attr,
                    proxy_share=m.sum() / 2.0e6 / z.heat_GWh,
                    extra=(np.nanmax(x1) + gen - z.peak_kw) / 1000,
                    min_extra=(peak_limits(x1, z.nameplate_kw, gen * 8760)[0] - z.peak_kw) / 1000,
                    above_even_zero_chp=np.nanmax(x1) > k,
                )
            )
        if not z.chp or z.peak_kw > k:
            continue
        ok = np.isfinite(x)
        for scenario, base in [("favourable", x), ("constant", x + gen)]:
            # Favourable ignores the entire loss of electricity generation, intentionally.
            # A threshold of zero means that the base already exceeds the screen or binds.
            ratio = np.nanmin((k - base[unit > 0]) / unit[unit > 0])
            share = 0 if np.nanmax(base) > k else min(1, max(0, ratio))
            total = base + F * unit
            filled = filling(base, wall[select])
            for hours in (0, 2, 6, 24):
                # Optimistic variant allows missing demand to be zero, useful for a lower bound.
                xx = np.nan_to_num(base) if scenario == "favourable" else filled
                m = storage_peak(xx, q * F, cop, hours)
                stress.append(
                    dict(
                        **attr,
                        dispatch=scenario,
                        hours=hours,
                        no_store_threshold=share,
                        exceeds=m > k,
                        excess_MW=(m - k) / 1000,
                    )
                )
            # Observed energy only, maximum grid supply and zero net import in gaps.
            # The denominator is all half-hours, so each count is a lower limit.
            series = np.where(ok, total - k, 0)
            duration.append(
                dict(
                    **attr,
                    dispatch=scenario,
                    exceed_h=0.5 * np.sum(series > 0),
                    exceed_days=(series.reshape(-1, 48) > 0).any(axis=1).sum(),
                    peak_day_kwh=0.5 * series.clip(min=0).reshape(-1, 48).sum(axis=1).max(),
                    excess_mwh=0.5 * series.clip(min=0).sum() / 1.0e3,
                    grid_limit=k,
                    screen_share=share,
                )
            )
    for name, lst in [
        ("matched_gas_sensitivity", check),
        ("duration", duration),
        ("tank_check", stress),
    ]:
        d = pd.DataFrame(lst)
        d.to_csv(HERE / (name + ".csv"), index=False)
        if name == "tank_check":
            print(
                d.groupby(["year", "dispatch", "hours"])
                .agg({"exceeds": "sum", "excess_MW": "median"})
                .round(3)
            )
        else:
            print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
