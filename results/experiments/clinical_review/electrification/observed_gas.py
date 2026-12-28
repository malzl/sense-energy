"""Can the two largest gas streams at matched hospitals reproduce the screen?

Keep only simultaneous gas, weather and electricity observations in 2024/25.
No inference about plant operation from gas consumption alone.
"""

import numpy as np
import pandas as pd
from heat_profiles import DATA, HERE, H, temperatures
from scenarios import B, heat


def main():
    a = np.load(H / "panel.npz")
    r = pd.read_csv(H / "roster.csv").sort_values("j")
    r = r[r.acute].copy()
    r.index = [f"H{j:02d}" for j in range(1, len(r) + 1)]
    est = pd.read_csv(HERE / "matched_gas.csv").set_index("label")
    match = pd.read_csv(HERE / "matched.csv").query("year==2024").set_index("label")
    r = r.loc[est.index]
    wall = pd.to_datetime(a["wall"], unit="ns")
    ts = temperatures(r.site, a["utc"])
    meters = DATA / "processed/gas/meter"
    ids = pd.read_parquet(meters / "series_index.parquet").set_index("series_id")
    g = pd.read_parquet(meters / "wide_raw.parquet")
    assert (wall == g.index.tz_localize(None)).all()
    # Disjoint financial years. This check is separate from the June-to-May fit.
    prev = (wall >= "2023-04") & (wall < "2024-04")
    target = (wall >= "2024-04") & (wall < "2025-04")
    rows = []
    slopes = []
    for label, row in r.iterrows():
        cap = match.loc[label, "cap_kva"]
        v = g.loc[:, ids.site_code.reindex(g.columns) == row.site]
        meter = v[prev].sum().idxmax()
        gas = 2 * v[meter].to_numpy(float)
        T = ts[row.site]
        hist = gas[prev].reshape(-1, 48)
        valid = np.isfinite(hist).all(1)
        temp = T[prev].reshape(-1, 48)
        good = valid & (temp.mean(1) > B)
        assert good.sum() >= 30
        med = np.median(hist[good], axis=0)
        x = a["y"][target, row.j].astype(float) * 2
        y = gas[target]
        common = np.isfinite(x + y)
        cold = T[target].reshape(-1, 48).mean(1)
        lim = np.quantile(cold, 0.10)
        attr = dict(
            label=label,
            train_days=valid.sum(),
            warm_days=good.sum(),
            paired_slots=common.sum(),
            fraction=common.mean(),
            cold_fraction=common[np.repeat(cold <= lim, 48)].mean(),
        )
        _, cop = heat(T[target], None, 1, 0)
        # Compare actual daily and interval gas load with the warm day reference.
        # Full-day sensitivity uses only complete days.
        delta = y - np.tile(med, 365)
        obs = {"half-hour": delta, "day": np.repeat(np.mean(delta.reshape(-1, 48), axis=1), 48)}
        # Independently re-estimate the sensitivity to temperature in the previous FY.
        for cutoff in (12.0, 13.5, 15.5, 17.0, 18.5):
            h = np.maximum(cutoff - temp, 0).mean(1)
            b, a0 = np.polyfit(h[valid], hist[valid].mean(1), 1)
            if cutoff == B:
                obs["weather"] = b * np.maximum(cutoff - T[target], 0)
            # Pairs bootstrap by calendar block, conditional on observed days.
            groups = np.arange(len(h))[valid] // 14
            vals = h[valid]
            out = hist[valid].mean(1)
            sums = np.stack(
                [
                    np.bincount(groups, weights=z)
                    for z in [np.ones_like(vals), vals, out, vals * vals, vals * out]
                ]
            )
            k = sums.shape[1]
            draws = np.random.default_rng(413).multinomial(k, np.full(k, 1 / k), 3999) @ sums.T
            n, sx, sy, sxx, sxy = draws.T
            bs = (sxy * n - sx * sy) / (sxx * n - sx * sx)
            load = 0.85 * np.maximum(cutoff - T[target], 0) / cop
            need = np.min((cap - x[common & (load > 0)]) / load[common & (load > 0)])
            low, high = np.quantile(bs, [0.025, 0.975])
            fitted = a0 + b * np.maximum(cutoff - T[target], 0).reshape(-1, 48).mean(1)
            truth = y.reshape(-1, 48).mean(1)
            r2 = 1 - np.nansum((truth - fitted) ** 2) / np.nansum((truth - np.nanmean(truth)) ** 2)
            slopes.append(
                dict(
                    **attr,
                    cutoff=cutoff,
                    gas_kw_per_K=b,
                    lo=low,
                    hi=high,
                    required_kw_per_K=need,
                    exceeds_at_low=low > need,
                    r2=r2,
                    days_verified=np.isfinite(truth).sum(),
                )
            )
        for key, d in obs.items():
            use = common & np.isfinite(d)
            net = 0.85 * np.maximum(d, 0) / cop
            # Deliberately allow zero loss of local electricity generation.
            imp = x + net
            pos = use & (net > 0)
            fraction = np.min((cap - x[pos]) / net[pos])
            over = use & (imp > cap)
            days = over.reshape(-1, 48).any(1)
            rows.append(
                dict(
                    **attr,
                    mode=key,
                    usable=use.sum(),
                    MW_peak=x[use].max() / 1000,
                    MW_extra=(imp[use].max() - x[use].max()) / 1000,
                    MW_over=(imp[use].max() - cap) / 1000,
                    min_share_of_proxy=fraction,
                    exceed_hours=over.sum() / 2,
                    exceed_days=days.sum(),
                    cold_days=(days & (cold <= lim)).sum(),
                    hours_at_50pct=np.sum(use & ((x + net / 2) > cap)) / 2,
                )
            )
    for name, d in [("gas_concurrent", rows), ("gas_slopes", slopes)]:
        t = pd.DataFrame(d)
        print(t.round(3).to_string(index=False))
        t.to_csv(HERE / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
