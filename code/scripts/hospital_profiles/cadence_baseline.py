"""Half-hourly forecast refresh experiment on the v2 panel, CPU only.

    NUMBA_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 .venv/bin/python code/scripts/hospital_profiles/cadence_baseline.py

No individual forecasts or identifiers are written. See baseline.md alongside the output.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import DAYS, ISSUE_SLOT, OUT, SEED, load_panel  # noqa: E402

DEST = OUT.parent / "clinical_review/profiles/cadence"
STEPS = 336
ANCHOR = ISSUE_SLOT + 1
CADENCES = np.array([1, 2, 6, 12, 24, 48])
N_POLICIES = len(CADENCES)
BLOCK = 14 * 48
CAL_START = "2025-01-01"
DRAWS = 3999


def inputs():
    panel, roster = load_panel()
    assert roster.j.tolist() == list(range(77))
    y = np.ascontiguousarray(panel["y"].T, dtype=np.float64)
    hist = np.ascontiguousarray(panel["hist"].T, dtype=np.float64)
    assert np.nanmin(y) >= 0 and np.isfinite(hist).all()
    # The latest matching weekday and wall-clock slot is at least one week back.
    # It always precedes the issue, even at the 336th half-hour.
    base = np.full_like(hist, np.nan)
    base[:, 4 * STEPS :] = np.median(
        [hist[:, k * STEPS : -(4 - k) * STEPS] for k in range(4)], axis=0
    )
    revision = np.roll(hist - base, 1, axis=1)
    counts = np.pad(np.cumsum(np.isfinite(y), axis=1, dtype="i4"), ((0, 0), (1, 0)))
    eligible = np.zeros_like(y, bool)
    eligible[:, STEPS:] = (counts[:, STEPS:-1] - counts[:, : -STEPS - 1] >= 269) & (
        counts[:, STEPS:-1] - counts[:, STEPS - 48 : -49] > 0
    )
    cases = pd.read_parquet(OUT / "cases/d01.parquet", columns=["j", "last", "eligible"])
    assert np.array_equal(eligible[cases.j, cases["last"] + 1], cases.eligible)
    index = np.arange(y.shape[1])
    assert np.array_equal(index % 48, panel["slot"])
    # Max consecutive count of ordinary slots up to and including the target.
    span = index - np.maximum.accumulate(np.where(panel["clock_change"], index, -1))
    # For every retained path each half hour also takes 30 actual minutes.
    ordinary = span[:-1] > 0
    assert np.all(np.diff(panel["utc"])[ordinary] == 1_800_000_000_000)
    dates = pd.DatetimeIndex(panel["wall"])
    start, cal, test, last = dates.get_indexer(
        pd.to_datetime([DAYS["train"][0], CAL_START, *DAYS["test"]])
    )
    assert 5 * STEPS < start < cal < test < last and last + 48 == y.shape[1]
    return (y, base, revision, eligible, span, start, cal, test), roster.scale_kwh.to_numpy()


def age_indices():
    # t is a target interval start, h is the number of slots from decision to start.
    # The latest scheduled issue is at or before decision t-h.
    slot = np.arange(48)[:, None, None]
    h = np.arange(STEPS)[None, :, None]
    ages = h + (slot - h - ANCHOR) % CADENCES
    assert np.array_equal(ages[:, :, 0], np.broadcast_to(h[0, :, 0], (48, STEPS)))
    assert np.all(np.diff(ages, axis=-1) >= 0)
    assert np.all((slot - ages - ANCHOR) % CADENCES == 0)
    assert np.array_equal((ages[:, :, -1] < STEPS).sum(0), np.minimum(48, STEPS - np.arange(STEPS)))
    return np.ascontiguousarray(ages)


@njit
def fit_site(y, base, rev, ok, span, start, cal, test):
    """Fit a bounded revision slope then calibrate the full residual law per lead."""
    sizes = np.zeros((STEPS, 2), np.int64)
    slopes = np.zeros(STEPS)
    err = np.empty((STEPS, test - cal))
    prefix = np.zeros((STEPS, test - cal + 1))
    weighted = np.zeros((STEPS, test - cal + 1))
    for h in range(STEPS):
        xy = 0.0
        xx = 0.0
        for t in range(start + h, cal):
            s = t - h
            if span[t] > h and ok[s] and np.isfinite(y[t]):
                xy += (y[t] - base[t]) * rev[s]
                xx += rev[s] ** 2
                sizes[h, 0] += 1
        beta = max(0.0, min(1.0, xy / xx)) if xx > 0.0 else 0.0
        slopes[h] = beta
        n = 0
        for t in range(cal + h, test):
            s = t - h
            if span[t] > h and ok[s] and np.isfinite(y[t]):
                err[h, n] = y[t] - base[t] - beta * rev[s]
                n += 1
        sizes[h, 1] = n
        if n == 0:
            continue
        err[h, :n].sort()
        for i in range(n):
            prefix[h, i + 1] = prefix[h, i] + err[h, i]
            weighted[h, i + 1] = weighted[h, i] + ((2 * i + 1 - n) / n) * err[h, i]
    return slopes, sizes, err, prefix, weighted


@njit(inline="always")
def score(y, mu, errors, prefix, weighted, n):
    """Exact scores for the empirical ensemble max(0,mu+error).

    CRPS = E|X-y| - E|X-X'|/2. Sorted sums evaluate both terms in log(n)
    time, including members clipped at zero. p10, p50, p90 use inverse ECDF.
    """
    k = np.searchsorted(errors[:n], y - mu)
    z = np.searchsorted(errors[:n], -mu) if mu + errors[0] < 0 else 0
    abs_total = (2 * k - n) * y + (n + z - 2 * k) * mu + prefix[n] + prefix[z] - 2 * prefix[k]
    spread_total = weighted[n] - weighted[z] + mu * z * (n - z) / n
    crps = (abs_total - spread_total) / n
    low = max(0.0, mu + errors[(n - 1) // 10])
    med = max(0.0, mu + errors[(n - 1) // 2])
    high = max(0.0, mu + errors[(9 * n - 1) // 10])
    return crps, abs(med - y), (1.0 if low <= y <= high else 0.0), high - low, med - y


@njit
def evaluate_site(
    y, base, rev, ok, span, start, cal, test, ages, matched, fresh, counts, exclusions
):
    beta, sizes, err, prefix, weighted = fit_site(y, base, rev, ok, span, start, cal, test)
    if sizes.min() == 0:
        return beta, sizes
    scores = np.empty((STEPS, BLOCK, 5))
    for b in range(matched.shape[0]):
        lo = test + b * BLOCK
        hi = min(len(y), lo + BLOCK)
        # Forecast each actual issue-target pair once, then reuse it until refresh.
        for h in range(STEPS):
            for t in range(lo, hi):
                if not np.isfinite(y[t]) or t - h < test or span[t] <= h or not ok[t - h]:
                    continue
                mu = base[t] + beta[h] * rev[t - h]
                val = score(y[t], mu, err[h], prefix[h], weighted[h], sizes[h, 1])
                for i in range(5):
                    scores[h, t - lo, i] = val[i]
                if (t - h) % 48 == ANCHOR:
                    counts[b, h, 1] += 1
                    for i in range(5):
                        fresh[b, h, 0, i] += val[i]
                    fresh[b, h, 0, 5] += (h + 1) * 0.5
        for h in range(STEPS):
            for t in range(lo, hi):
                if not np.isfinite(y[t]):
                    continue
                a = ages[t % 48, h]
                oldest = a[-1]
                if oldest >= STEPS:
                    exclusions[h, 0] += 1
                    continue
                if t - oldest < test:
                    exclusions[h, 1] += 1
                    continue
                if span[t] <= oldest:
                    exclusions[h, 2] += 1
                    continue
                valid = True
                for p in range(N_POLICIES):
                    if not ok[t - a[p]]:
                        valid = False
                        break
                if not valid:
                    exclusions[h, 3] += 1
                    continue
                counts[b, h, 0] += 1
                for p in range(N_POLICIES):
                    for i in range(5):
                        matched[b, h, p, i] += scores[a[p], t - lo, i]
                    matched[b, h, p, 5] += (a[p] + 1) * 0.5
    return beta, sizes


@njit(parallel=True)
def evaluate(y, base, rev, ok, span, start, cal, test, ages):
    sites = y.shape[0]
    blocks = (y.shape[1] - test + BLOCK - 1) // BLOCK
    shape = (sites, blocks, STEPS)
    matched = np.zeros(shape + (N_POLICIES, 6))
    fresh = np.zeros(shape + (1, 6))
    counts = np.zeros(shape + (2,), np.int64)
    exclusions = np.zeros((sites, STEPS, 4), np.int64)
    beta = np.zeros((sites, STEPS))
    sizes = np.zeros((sites, STEPS, 2), np.int64)
    for j in prange(sites):
        beta[j], sizes[j] = evaluate_site(
            y[j],
            base[j],
            rev[j],
            ok[j],
            span,
            start,
            cal,
            test,
            ages,
            matched[j],
            fresh[j],
            counts[j],
            exclusions[j],
        )
    return matched, fresh, counts, exclusions, beta, sizes


def check_scores():
    rng = np.random.default_rng(SEED)
    for n in [1, 2, 5, 10, 101, 300]:
        e = np.sort(np.round(rng.normal(size=n), 1))
        s = np.r_[0, np.cumsum(e)]
        w = np.r_[0, np.cumsum(e * (2 * np.arange(n) + 1 - n) / n)]
        for mu in [-10.0, -0.1, 0.0, 0.8, 5.0]:
            x = np.maximum(0.0, mu + e)
            lower, median, upper = np.quantile(x, [0.1, 0.5, 0.9], method="inverted_cdf")
            for y in [0.0, lower, median, upper, 1.0, 10.0]:
                crps = np.abs(x - y).mean() - 0.5 * np.abs(x[:, None] - x).mean()
                expected = [
                    crps,
                    abs(median - y),
                    float(lower <= y <= upper),
                    upper - lower,
                    median - y,
                ]
                np.testing.assert_allclose(score(y, mu, e, s, w, n), expected, atol=1e-12)


def check_policy(args, matched, fresh, counts):
    """Rebuild sample scores independently with materialised ensembles and a schedule grid."""
    y, base, rev, ok, span, start, cal, test = args
    j = np.isfinite(y[:, test : test + BLOCK]).sum(axis=1).argmax()
    slots = np.arange(test, test + BLOCK)
    schedules = [np.arange(test + ANCHOR - 48, slots[-1] + 1, step) for step in CADENCES]
    fitted = {}

    def direct(t, s):
        delay = t - s
        if delay not in fitted:

            def sample(a, b):
                u = np.arange(a, b - delay)
                u = u[ok[j, u] & (span[u + delay] > delay) & np.isfinite(y[j, u + delay])]
                return rev[j, u], y[j, u + delay] - base[j, u + delay]

            x, r = sample(start, cal)
            slope = np.clip(np.linalg.lstsq(x[:, None], r, rcond=None)[0][0], 0.0, 1.0)
            x, r = sample(cal, test)
            fitted[delay] = slope, np.sort(r - slope * x)
        slope, errors = fitted[delay]
        x = np.maximum(0.0, base[j, t] + slope * rev[j, s] + errors)
        obs = y[j, t]
        # Numerical integration of the empirical quantile loss at rank midpoints.
        delta = obs - x
        tau = (np.arange(len(x)) + 0.5) / len(x)
        crps = 2 * np.maximum(tau * delta, (tau - 1) * delta).mean()
        lo, med, hi = np.quantile(x, [0.1, 0.5, 0.9], method="inverted_cdf")
        return [crps, abs(med - obs), lo <= obs <= hi, hi - lo, med - obs, (delay + 1) / 2]

    for delay in [0, 47, 289, 335]:
        accum = np.zeros((N_POLICIES, 6))
        issued = np.zeros(6)
        n = m = 0
        for t in slots:
            decision = t - delay
            if decision < test or not np.isfinite(y[j, t]):
                continue
            origins = np.array([s[s <= decision][-1] for s in schedules])
            if origins[-1] == decision and ok[j, decision] and span[t] > delay:
                issued += direct(t, decision)
                m += 1
            earliest = origins.min()
            if earliest < test or t - earliest >= min(span[t], STEPS) or not ok[j, origins].all():
                continue
            accum += np.array([direct(t, s) for s in origins])
            n += 1
        assert n and m
        np.testing.assert_array_equal([n, m], counts[j, 0, delay])
        np.testing.assert_allclose(issued, fresh[j, 0, delay, 0], atol=1e-8)
        np.testing.assert_allclose(accum, matched[j, 0, delay], atol=1e-8)


def run():
    t0 = time.time()
    check_scores()
    args, scale = inputs()
    ages = age_indices()
    print("Validated empirical scores, clock and eligibility", flush=True)
    matched, fresh, counts, exclusions, beta, sizes = evaluate(*args, ages)
    print(
        "Evaluation seconds",
        round(time.time() - t0, 1),
        "fit/cal minimum",
        sizes.min((0, 1)),
        flush=True,
    )
    assert sizes.min() >= 500
    assert np.all(counts.sum(1) > 0)
    nobs = np.isfinite(args[0][:, args[-1] :]).sum()
    assert np.all(counts[..., 0].sum((0, 1)) + exclusions.sum((0, 2)) == nobs)
    assert np.array_equal(counts[:, :, -1, 0], counts[:, :, -1, 1])
    assert np.allclose(matched[:, :, -1], fresh[:, :, -1])
    check_policy(args, matched, fresh, counts)
    for scores in [matched, fresh]:
        assert np.isfinite(scores).all() and scores[..., :4].min() >= -1e-7
    DEST.mkdir(parents=True, exist_ok=True)
    write_tables(matched, fresh, counts, exclusions, beta, sizes, scale, nobs, ages)


def summarize(sums, counts, scales):
    """Match the v2 convention for normalized scores and pooled interval coverage."""
    means = sums / counts[..., None, None]
    scaled = (100 * means / scales[:, None, None]).mean(0)
    pooled = sums.sum(0) / counts.sum()
    return dict(
        crps_pct=scaled[:, 0],
        mae_pct=scaled[:, 1],
        cover80_pct=100 * pooled[:, 2],
        width80_kwh=pooled[:, 3],
        width80_pct=scaled[:, 3],
        bias_pct=scaled[:, 4],
        crps_kwh=pooled[:, 0],
        mae_kwh=pooled[:, 1],
        mean_age_h=pooled[:, 5],
    )


def bootstrap(sums, counts, scales, weights):
    """Paired calendar-block bootstrap of the gain relative to daily refresh."""
    sites, nblocks, policies, _ = sums.shape
    den = weights @ counts.T
    valid = (den > 0).all(1)
    assert valid.sum() > 0.99 * DRAWS
    out = {}
    for i, metric in enumerate(["crps", "mae"]):
        gain = 100 * (sums[:, :, -1:, i] - sums[:, :, :, i]) / scales[:, None, None]
        num = weights @ gain.transpose(1, 0, 2).reshape(nblocks, -1)
        means = (num.reshape(DRAWS, sites, policies)[valid] / den[valid, :, None]).mean(1)
        out[metric + "_gain_vs_24h_low_pp"], out[metric + "_gain_vs_24h_high_pp"] = np.quantile(
            means, [0.025, 0.975], axis=0
        )
    return out


def tables(sums, counts, scale, rates):
    rng = np.random.default_rng(SEED)
    blocks = counts.shape[1]
    draws = rng.multinomial(blocks, np.ones(blocks) / blocks, DRAWS)
    bands = [(f"day_{k + 1}", 48 * k, 48 * k + 48) for k in range(7)]
    bands += [("all", 0, STEPS), ("full_phase_support", 0, STEPS - 47)]
    bands += [
        ("first_half_hour", 0, 1),
        ("first_hour", 0, 2),
        ("first_3h", 0, 6),
        ("first_6h", 0, 12),
        ("first_12h", 0, 24),
    ]

    def rows(name, lo, hi, with_ci):
        n = counts[:, :, lo:hi].sum(2)
        s = sums[:, :, lo:hi].sum(2)
        assert np.all(n.sum(1) > 0)
        data = dict(
            band=name,
            step_first=lo + 1,
            step_last=hi,
            refresh_h=rates / 2,
            n_sites=len(scale),
            n_pairs=n.sum(),
        )
        values = summarize(s.sum(1), n.sum(1), scale)
        if len(rates) > 1:
            for metric in ["crps", "mae"]:
                v = values[metric + "_pct"]
                data[metric + "_gain_vs_24h_pp"] = v[-1] - v
                data[metric + "_reduction_vs_24h_pct"] = 100 * (1 - v / v[-1])
            if with_ci:
                data.update(bootstrap(s, n, scale, draws))
        return pd.DataFrame({**data, **values})

    lead = pd.concat([rows("step", h, h + 1, False) for h in range(STEPS)], ignore_index=True)
    lead["lead_h"] = lead.step_last * 0.5
    bands = pd.concat([rows(name, lo, hi, True) for name, lo, hi in bands], ignore_index=True)
    return lead, bands


def write_tables(matched, fresh, counts, exclusions, beta, sizes, scale, nobs, ages):
    drops = exclusions.sum(0)
    support = pd.DataFrame(
        dict(
            lead_h=(np.arange(STEPS) + 1) / 2,
            observed_targets=nobs,
            phases_available_48=(ages[:, :, -1] < STEPS).sum(0),
            outside_24h_horizon=drops[:, 0],
            before_issue_window=drops[:, 1],
            clock_change_path=drops[:, 2],
            insufficient_history=drops[:, 3],
            matched_pairs=counts[:, :, :, 0].sum((0, 1)),
            fresh_1630_pairs=counts[:, :, :, 1].sum((0, 1)),
            train_min=sizes[:, :, 0].min(0),
            calibration_min=sizes[:, :, 1].min(0),
            calibration_median=np.median(sizes[:, :, 1], axis=0),
            revision_slope_median=np.median(beta, axis=0),
            revision_slope_p10=np.quantile(beta, 0.1, axis=0),
            revision_slope_p90=np.quantile(beta, 0.9, axis=0),
        )
    )

    def save(frame, key):
        frame.to_csv(DEST / ("baseline_" + key + ".csv"), index=False, float_format="%.9g")

    save(support, "support")
    for mode, scores, index, rates in [
        ("refresh", matched, 0, CADENCES),
        ("fresh_1630", fresh, 1, CADENCES[-1:]),
    ]:
        lead, bands = tables(scores, counts[:, :, :, index], scale, rates)
        if mode == "refresh":
            assert np.allclose(
                lead.query("refresh_h==0.5").mean_age_h, lead.query("refresh_h==0.5").lead_h
            )
            assert np.allclose(lead.query("lead_h==168").crps_gain_vs_24h_pp, 0)
        else:
            assert np.allclose(lead.mean_age_h, lead.lead_h)
        save(lead, mode + "_leads")
        save(bands, mode + "_bands")
        print(
            mode,
            bands.query("refresh_h in [0.5,24]")[
                [
                    "band",
                    "refresh_h",
                    "n_pairs",
                    "crps_pct",
                    "mae_pct",
                    "cover80_pct",
                    "width80_pct",
                ]
            ]
            .round(4)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    run()
