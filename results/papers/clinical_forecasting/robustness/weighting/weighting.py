"""Paired sensitivity analyses for the clinical paper. CPU only. Output is aggregate.

Run from the repository root with
.venv/bin/python -B results/papers/clinical_forecasting/robustness/weighting/weighting.py
"""

import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
PAPER = OUT.parents[1]
DATA = PAPER.parents[1] / "experiments" / "hospital_forecast_v2"
LEVELS = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
COMMON = np.array([0, 1, 3, 6, 9, 11, 12])
DRAWS, SEED = 3999, 413
H, C, T, W = ("large_c32768_" + suffix for suffix in ["none", "flag", "tempclim", "temp"])
RF, LF, LW, LT = "lgb_long_refit", "lgb_long", "lgb_long_temp", "lgb_long_tempclim"
PAIRS = {
    1: [
        ("history_refit", H, RF),
        ("calendar_history", C, H),
        ("daily_calendar", W, C),
        ("daily_typical", W, T),
        ("tree_daily_calendar", LW, LF),
        ("tree_daily_typical", LW, LT),
        ("daily_tree_daily", W, LW),
    ],
    14: [("history_refit", H, RF)],
}


def crps(y, q, p):
    """Integrate the squared CDF errors exactly, independently of the archive scorer.

    The quantile function is linear between retained knots and constant in both tails.
    Each interval from a to b contributes its length times (a² + ab + b²)/3, where
    a and b denote the CDF errors at that segment's two ends. Split at the observation.
    """
    s = np.maximum(0.0, q[:, 0] - y) + np.maximum(0.0, y - q[:, -1])
    for k in range(len(p) - 1):
        a, b = p[k : k + 2]
        width = q[:, k + 1] - q[:, k]
        left = np.clip(y - q[:, k], 0, width)
        frac = np.divide(left, width, out=np.zeros_like(left), where=width > 0)
        f = a + frac * (b - a)
        s += (
            left * (a * a + a * f + f * f)
            + (width - left) * ((1 - f) ** 2 + (1 - b) * (1 - f) + (1 - b) ** 2)
        ) / 3
    return s


def load():
    r = pd.read_csv(DATA / "roster.csv").sort_values("j")
    assert len(r) == 77 and (r.j.to_numpy() == np.arange(77)).all()
    assert r.trust.nunique() == 18 and r.acute.sum() == 11
    with np.load(DATA / "panel.npz") as p:
        y = p["y"]
        day = pd.DatetimeIndex(p["day"])
    scale = r.scale_kwh.to_numpy()
    training = (day >= "2023-06-01") & (day <= "2025-03-30")
    np.testing.assert_allclose(np.nanmean(y[training].astype(float), axis=0), scale, rtol=1e-6)
    eric = pd.read_csv(DATA / "sensitivity" / "eric_screen.csv").sort_values("j")
    assert np.array_equal(eric.j, r.j)
    ok = eric.flag.eq("ok").to_numpy()
    assert np.array_equal(ok, eric.coverage_fy.ge(0.8) & eric.energy_ratio.between(0.65, 1.5))
    assert ok.sum() == 48
    weights = {
        "site": np.ones(len(r)),
        "trust": 1 / r.trust.map(r.trust.value_counts()).to_numpy(),
        "import": scale,
        "ERIC": ok,
        "acute": r.acute.to_numpy(),
        "other": ~r.acute.to_numpy(),
    }
    return r, y, {k: v / v.sum() for k, v in weights.items()}


def totals(lead, r, y, pairs):
    """Sum CRPS over exactly the same observations for every model at a given lead."""
    c = pd.read_parquet(DATA / f"cases/d{lead:02d}.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    j = c.j.to_numpy()
    assert np.array_equal(c.site, r.site.to_numpy()[j])
    assert not c.duplicated(["day", "j"]).any()
    day = (c.day - pd.Timestamp("2025-06-01")).dt.days.to_numpy()
    assert day.min() == 0 and day.max() == 341
    ix = c["first"].to_numpy()[:, None] + np.arange(48)
    obs = y[ix, j[:, None]].astype(float)
    usable = np.isfinite(obs) & ~c.clock_change.to_numpy()[:, None]
    n = usable.sum(1)
    np.testing.assert_array_equal(n, c.observed.where(~c.clock_change, 0))
    assert ((n > 0).sum(), n.sum()) == {1: (25206, 1199016), 14: (25205, 1197453)}[lead]
    assert np.unique(day[n > 0]).size == 340

    def grid(v):
        arr = np.zeros((342, len(r)))
        arr[day, j] = v
        return arr

    counts = grid(n)
    result = {13: {}, 7: {}}
    for model in sorted({m for _, a, b in pairs for m in (a, b)}):
        q = np.load(DATA / f"forecasts/d{lead:02d}/{model}.npy", mmap_mode="r")
        assert q.shape == (*obs.shape, 13)
        both = {nq: np.zeros(len(c)) for nq in result}
        for start in range(0, len(c), 2048):
            part = slice(start, start + 2048)
            mask = usable[part]
            z = obs[part][mask]
            qq = q[part][mask].astype(float)
            assert np.isfinite(qq).all() and (qq >= 0).all() and (np.diff(qq, axis=1) >= 0).all()
            case = np.nonzero(mask)[0]
            for nq, keep in ((13, slice(None)), (7, COMMON)):
                v = crps(z, qq[:, keep], LEVELS[keep])
                both[nq][part] = np.bincount(case, weights=v, minlength=len(mask))
        for nq, v in both.items():
            result[nq][model] = grid(v)
        print(f"lead {lead} day, completed {model}", flush=True)
    return counts, result


def estimate(lead, r, weight, counts, sums, pairs):
    scale = r.scale_kwh.to_numpy()
    trust = pd.factorize(r.trust, sort=True)[0]
    out, shifts = [], []
    for nq, metrics in sums.items():
        score = {k: 100 * v.sum(0) / counts.sum(0) / scale for k, v in metrics.items()}
        for ndays in (7, 14, 28) if nq == 13 else (14,):
            start = np.arange(0, len(counts), ndays)
            nb = len(start)
            draw = np.random.default_rng(SEED).multinomial(nb, np.full(nb, 1 / nb), size=DRAWS)
            den = draw @ np.add.reduceat(counts, start, axis=0)
            for tag, a, b in pairs:
                diff = score[a] - score[b]
                top = draw @ np.add.reduceat(metrics[a] - metrics[b], start, axis=0)
                boot = 100 * np.divide(top, den, out=np.zeros_like(top), where=den > 0) / scale
                if nq == 13 and ndays == 14:
                    # Contrast the changes on identical calendar draws. Subtracting
                    # marginal interval endpoints would lose the shared variation.
                    ok = (den > 0).all(1)
                    for target, ref in [("import", "site"), ("trust", "site"), ("acute", "other")]:
                        offset = weight[target] - weight[ref]
                        lo, hi = np.quantile(boot[ok] @ offset, [0.025, 0.975])
                        shifts.append(
                            dict(
                                lead=lead,
                                pair=tag,
                                contrast=f"{target}_minus_{ref}",
                                shift_pp=diff @ offset,
                                lo_pp=lo,
                                hi_pp=hi,
                                valid_draws=ok.sum(),
                            )
                        )
                for scheme, w in weight.items():
                    if nq == 7 and scheme != "site":
                        continue
                    if ndays != 14 and scheme not in ("site", "trust", "import"):
                        continue
                    include = w > 0
                    ok = (den[:, include] > 0).all(1)
                    assert ok.sum() > 0
                    low, high = np.quantile(boot[ok] @ w, [0.025, 0.975])
                    est = w @ diff
                    omit = np.array(
                        [
                            np.average(diff[trust != k], weights=w[trust != k])
                            for k in np.unique(trust[include])
                        ]
                    )
                    grouped = np.array(
                        [
                            np.average(diff[trust == k], weights=w[trust == k])
                            for k in np.unique(trust[include])
                        ]
                    )
                    if scheme == "trust":
                        np.testing.assert_allclose(grouped.mean(), est)
                    if scheme == "import":
                        delta = (metrics[a].sum(0) - metrics[b].sum(0)) / counts.sum(0)
                        np.testing.assert_allclose(100 * delta.sum() / scale.sum(), est)
                    out.append(
                        dict(
                            lead=lead,
                            pair=tag,
                            model=a,
                            reference=b,
                            quantiles=nq,
                            weight=scheme,
                            block_days=ndays,
                            sites=include.sum(),
                            trusts=len(omit),
                            site_days=(counts[:, include] > 0).sum(),
                            observed_slots=counts[:, include].sum(),
                            calendar_blocks=nb,
                            valid_draws=ok.sum(),
                            model_pct=score[a] @ w,
                            ref_pct=score[b] @ w,
                            delta_pp=est,
                            lo_pp=low,
                            hi_pp=high,
                            sites_improved=(diff[include] < 0).sum(),
                            trusts_improved=(grouped < 0).sum(),
                            drop_trust_min=omit.min(),
                            drop_trust_max=omit.max(),
                        )
                    )
    return out, shifts


def check_paper(rows):
    full = rows[(rows.weight == "site") & (rows.quantiles == 13) & (rows.block_days == 14)]
    base = PAPER / "analysis"
    d = pd.read_csv(base / "pairs.csv").rename(columns={"rival": "reference"})
    t = pd.read_csv(base / "temperature_pairs.csv").query("period=='test'").assign(lead=1)
    archive = pd.concat([d, t]).set_index(["lead", "model", "reference"]).sort_index()
    for row in full.itertuples():
        other = archive.loc[(row.lead, row.model, row.reference)]
        np.testing.assert_allclose(
            [row.delta_pp, row.lo_pp, row.hi_pp, row.sites_improved, row.valid_draws],
            [other.change, other.lo, other.hi, other.sites_better, other.draws],
            atol=1e-7,
            rtol=0,
        )
    eric = rows[(rows.weight == "ERIC") & (rows.lead == 1) & (rows.pair == "history_refit")].iloc[0]
    ref = pd.read_csv(base / "sample.csv").query("sample=='ERIC'").iloc[0]
    np.testing.assert_allclose(
        [eric.delta_pp, eric.lo_pp, eric.hi_pp], [ref.change, ref.lo, ref.hi], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(rows.model_pct - rows.ref_pct, rows.delta_pp, atol=1e-10)


def main():
    roster, y, weights = load()
    concentration = []
    for scheme, w in weights.items():
        concentration.append(
            dict(
                weight=scheme,
                sites=(w > 0).sum(),
                acute_share_pct=100 * w[roster.acute.to_numpy()].sum(),
                largest_site_pct=100 * w.max(),
                five_largest_weights_pct=100 * np.sort(w)[-5:].sum(),
            )
        )
    result, shifts = [], []
    for lead, pairs in PAIRS.items():
        counts, loss = totals(lead, roster, y, pairs)
        pairs_out, weight_shifts = estimate(lead, roster, weights, counts, loss, pairs)
        result.extend(pairs_out)
        shifts.extend(weight_shifts)
    result = pd.DataFrame(result)
    check_paper(result)
    summary = result.copy()
    summary["analysis"] = np.where(
        summary.quantiles == 7,
        "seven_knots",
        np.where(
            summary.block_days == 14,
            summary.weight,
            summary.weight + "_" + summary.block_days.astype(str) + "d",
        ),
    )
    compact = summary.pivot(index=["lead", "pair"], columns="analysis", values="delta_pp")
    compact = compact[["site", "trust", "import", "ERIC", "acute", "other", "seven_knots"]]
    print(compact.round(4).to_string())
    print("All saved primary estimates and intervals reproduced to 1e-7.", flush=True)
    for name, tab in (
        ("comparisons", result),
        ("summary", compact.reset_index()),
        ("weights", pd.DataFrame(concentration)),
        ("shifts", pd.DataFrame(shifts)),
    ):
        tab.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
