"""Descriptive site groupings from pretest electricity profiles only.

Run with .venv/bin/python -B code/scripts/hospital_profiles/site_clusters.py.
Only the aggregate diagnostics go to disk. load_clusters() is the fast join API.
"""

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DEST = PANEL.parent / "clinical_review/profiles/sites/clusters"
FIRST = "2023-06-01"
LAST = "2025-03-30"
SEED = 20261213
K = 4
CANDIDATES = range(2, 7)
REPEATS = 300
N_PERMUTATIONS = 199
FEATURES = ["weekday_rise_pct", "weekend_drop_pct", "weekly_change_pct"]
LABELS = [
    "Weaker cycle, lower variation",
    "Weaker cycle, higher variation",
    "Stronger cycle, lower variation",
    "Stronger cycle, higher variation",
]


def month_profile(y, weekday):
    """Use only original observations. Each seven-day difference stays within its month."""
    wd, we = y[weekday], y[~weekday]
    delta = np.abs(y[7:] - y[:-7])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        weekday_profile = np.nanmedian(wd, axis=0)
        weekend_profile = np.nanmedian(we, axis=0)
        level = weekday_profile.mean(0)
        rise = weekday_profile[18:34].mean(0) - weekday_profile[:12].mean(0)
        week_change = np.nanmedian(delta, axis=(0, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            features = np.column_stack(
                [rise / level, 1 - weekend_profile.mean(0) / level, week_change / level]
            )
    valid = (
        (np.isfinite(wd).mean((0, 1)) > 0.5)
        & (np.isfinite(we).mean((0, 1)) > 0.5)
        & (np.isfinite(delta).mean((0, 1)) > 0.4)
        & (level > 0)
        & np.isfinite(features).all(1)
    )
    features[~valid] = np.nan
    return features


@lru_cache(maxsize=1)
def _months():
    with np.load(PANEL / "panel.npz") as a:
        dates = pd.DatetimeIndex(a["day"][::48])
        keep = (dates >= FIRST) & (dates <= LAST)
        y = a["y"].reshape(len(dates), 48, -1)[keep].astype(float)
        assert y.shape[2] == 77
        y[(a["holiday"][::48].astype(bool) | a["clock_change"][::48])[keep]] = np.nan
        dates = dates[keep]
    assert dates.equals(pd.date_range(FIRST, LAST))
    month = dates.to_period("M")
    profiles = []
    for m in month.unique():
        selected = month == m
        profiles.append(month_profile(y[selected], dates[selected].weekday < 5))
    months = np.stack(profiles)
    assert np.isfinite(months[:, :, 0]).sum(0).min() >= 12
    return months


def axes(x, train):
    """Midrank scores relative to training sites, also usable for omitted trusts."""
    ranks = np.empty_like(x)
    for i in range(x.shape[1]):
        v = np.sort(x[train, i])
        mid = np.searchsorted(v, x[:, i], "left") + np.searchsorted(v, x[:, i], "right")
        ranks[:, i] = 50 * mid / len(v)
    scores = np.column_stack([ranks[:, :2].mean(1), ranks[:, 2]])
    return scores, (scores - scores[train].mean(0)) / scores[train].std(0)


def fit(z, k, train=None, starts=32):
    train = np.ones(len(z), bool) if train is None else train
    model = KMeans(n_clusters=k, n_init=starts, random_state=SEED).fit(z[train])
    return model.predict(z)


def reference():
    x = np.nanmedian(_months(), axis=0)
    scores, z = axes(x, np.ones(len(x), bool))
    with threadpool_limits(limits=1):
        ids = fit(z, K)
    centers = np.stack([z[ids == i].mean(0) for i in range(K)])
    # Give names based on the direction of each center, never on a site label.
    codes = 2 * (centers[:, 0] > 0).astype(int) + (centers[:, 1] > 0)
    assert sorted(codes) == list(range(K))
    return x, scores, z, codes[ids]


def load_clusters():
    """Return site indices, English labels and continuous pretest scores, ordered by j."""
    _, scores, _, group = reference()
    return pd.DataFrame(
        dict(
            j=np.arange(len(group)),
            cluster=np.asarray(LABELS)[group],
            cycle_score=scores[:, 0],
            variation_score=scores[:, 1],
        )
    )


def aligned(candidate, ref, train):
    """Match group names using only the training fold."""
    k = ref.max() + 1
    overlap = np.bincount(ref[train] * k + candidate[train], minlength=k * k).reshape(k, k)
    row, col = linear_sum_assignment(-overlap)
    order = np.empty(k, dtype=int)
    order[col] = row
    return order[candidate]


def trusts():
    # The only use of roster metadata is to define grouped validation folds and
    # to count how many different trusts are represented in each group.
    r = pd.read_csv(PANEL / "roster.csv", usecols=["j", "trust"]).sort_values("j")
    assert r.j.tolist() == list(range(77)) and r.trust.notna().all()
    return pd.factorize(r.trust.str.strip())[0]


def validate_trusts(x, ref):
    ids = trusts()
    predicted = np.zeros_like(ref)
    for t in np.unique(ids):
        train = ids != t
        _, z = axes(x, train)
        estimates = aligned(fit(z, ref.max() + 1, train), ref, train)
        predicted[~train] = estimates[~train]
    return predicted


@lru_cache(maxsize=1)
def month_samples():
    monthly = _months()
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(REPEATS):
        take = rng.integers(len(monthly), size=len(monthly))
        x = np.nanmedian(monthly[take], axis=0)
        samples.append(axes(x, np.ones(len(x), bool))[1])
    return np.array(samples)


@lru_cache(maxsize=5)
def diagnostics(k):
    x, _, z, group = reference()
    train = np.ones(len(group), bool)
    with threadpool_limits(limits=1):
        ref = group if k == K else fit(z, k)
        holdout = validate_trusts(x, ref)
        samples = np.stack([aligned(fit(v, k), ref, train) for v in month_samples()])
    ari = np.array([adjusted_rand_score(ref, p) for p in samples])
    silhouette = silhouette_samples(z, ref)
    resampled_sil = np.array(
        [silhouette_samples(v, p).mean() for v, p in zip(month_samples(), samples, strict=True)]
    )
    return ref, holdout, samples, ari, silhouette, resampled_sil


def load_assignments():
    """Add uncertainty diagnostics in memory. No individual assignments are saved."""
    frame = load_clusters()
    ref, holdout, samples, _, silhouette, _ = diagnostics(K)
    frame["month_recovery"] = (samples == ref).mean(0)
    frame["trust_recovered"] = holdout == ref
    frame["silhouette"] = silhouette
    frame["uncertain"] = ~frame.trust_recovered | (frame.month_recovery < 0.80) | (silhouette < 0)
    return frame


def shape_reference(z):
    """Measure geometric separation in clouds with the same marginal scores."""
    rng = np.random.default_rng(SEED + 1)
    values = []
    with threadpool_limits(limits=1):
        for _ in range(N_PERMUTATIONS):
            shuffled = z.copy()
            shuffled[:, 1] = rng.permutation(shuffled[:, 1])
            values.append(
                [silhouette_samples(shuffled, fit(shuffled, k)).mean() for k in CANDIDATES]
            )
    return np.asarray(values)


def robustness(x, z, ref):
    """Different time periods, clustering algorithm and feature scaling."""
    monthly = _months()
    train = np.ones(len(x), bool)
    results = []

    def add(name, pred):
        pred = aligned(pred, ref, train)
        results.append(
            dict(
                comparison=name,
                n_sites=len(ref),
                recovered=(pred == ref).sum(),
                agreement_pct=100 * (pred == ref).mean(),
                ari=adjusted_rand_score(ref, pred),
            )
        )

    with threadpool_limits(limits=1):
        halves = []
        for name, part in [("First 11 months", monthly[:11]), ("Last 11 months", monthly[11:])]:
            _, zpart = axes(np.nanmedian(part, axis=0), train)
            pred = fit(zpart, K)
            add(name, pred)
            halves.append(pred)
        matched = aligned(halves[1], halves[0], train)
        results.append(
            dict(
                comparison="First versus last 11 months",
                n_sites=len(ref),
                recovered=(matched == halves[0]).sum(),
                agreement_pct=100 * (matched == halves[0]).mean(),
                ari=adjusted_rand_score(*halves),
            )
        )
        add("Ward linkage", fcluster(linkage(z, method="ward"), K, criterion="maxclust") - 1)
        # Keep the two shape ranks separate, sharing the same total distance weight.
        ranks = x.argsort(axis=0).argsort(axis=0)
        assert all(len(np.unique(col)) == len(x) for col in x.T)
        scaled = (ranks - ranks.mean(axis=0)) / ranks.std(axis=0)
        scaled[:, :2] *= np.sqrt(0.5)
        add("Separate shape contrasts with half weight each", fit(scaled, K))
        # Raw units can make outliers influential. This is a scale sensitivity only.
        raw = (x - x.mean(0)) / x.std(0)
        raw = np.column_stack([raw[:, :2].mean(1), raw[:, 2]])
        raw /= raw.std(0)
        add("Standardized ratios without ranking", fit(raw, K))
        add("Omit own trust", diagnostics(K)[1])
    return pd.DataFrame(results)


def profiles(frame, x):
    trust = trusts()
    rows = []
    for name in LABELS + ["All sites"]:
        mask = (
            (frame.cluster == name).to_numpy() if name != "All sites" else np.ones(len(frame), bool)
        )
        selected = frame[mask]
        row = dict(
            cluster=name,
            n_sites=len(selected),
            trusts=len(np.unique(trust[mask])),
            min_months=np.isfinite(_months()[:, mask, 0]).sum(0).min(),
            median_silhouette=selected.silhouette.median(),
            negative_silhouette=(selected.silhouette < 0).sum(),
            month_recovery_pct=100 * selected.month_recovery.mean(),
            month_below_80=(selected.month_recovery < 0.8).sum(),
            trust_recovered=selected.trust_recovered.sum(),
            uncertain=selected.uncertain.sum(),
        )
        for key, val in zip(FEATURES, x[mask].T, strict=True):
            for q in [25, 50, 75]:
                row[key + f"_p{q}"] = np.percentile(val * 100, q)
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    DEST.mkdir(parents=True, exist_ok=True)

    def write(frame, name):
        assert not set(frame.columns) & {"j", "site", "trust"}
        frame.to_csv(DEST / (name + ".csv"), index=False, float_format="%.8g")
        print(frame.round(3).to_string(index=False), flush=True)

    x, _, z, group = reference()
    # Check that multiplying the whole profile by a constant leaves ratios unchanged.
    rng = np.random.default_rng(SEED)
    test = rng.lognormal(size=(30, 48, 3))
    weekdays = np.arange(30) % 7 < 5
    np.testing.assert_allclose(
        month_profile(test, weekdays), month_profile(test * np.array([3.0, 0.1, 100.0]), weekdays)
    )
    frame = load_assignments()
    write(profiles(frame, x), "profiles")
    write(robustness(x, z, group), "sensitivity")
    fits = []
    resampled = []
    for k in CANDIDATES:
        labels, holdout, samples, ari, silhouette, resampled_sil = diagnostics(k)
        recovery = (samples == labels).mean(0)
        fits.append(
            dict(
                k=k,
                minimum_group=np.bincount(labels).min(),
                maximum_group=np.bincount(labels).max(),
                silhouette=silhouette.mean(),
                trust_recovered=(holdout == labels).sum(),
                trust_ari=adjusted_rand_score(labels, holdout),
                months_mean_agreement_pct=100 * recovery.mean(),
                months_below_80=(recovery < 0.80).sum(),
                months_mean_ari=ari.mean(),
                months_ari_p05=np.quantile(ari, 0.05),
                months_ari_p95=np.quantile(ari, 0.95),
            )
        )
        resampled.append(resampled_sil)
        print("Completed month bootstrap for", k, flush=True)
    selection = pd.DataFrame(fits)
    selection["best_in_month_draws"] = np.bincount(
        np.argmax(resampled, axis=0), minlength=len(fits)
    )
    assert selection.loc[selection.silhouette.idxmax(), "k"] == K
    shuffled = shape_reference(z)
    selection["shuffled_silhouette_median"] = np.median(shuffled, axis=0)
    selection["shuffled_silhouette_p95"] = np.quantile(shuffled, 0.95, axis=0)
    selection["shuffled_equal_or_higher"] = (shuffled >= selection.silhouette.to_numpy()).sum(0)
    selection["shuffled_max_equal_or_higher"] = (
        shuffled.max(1)[:, None] >= selection.silhouette.to_numpy()
    ).sum(0)
    selection["shuffles"] = N_PERMUTATIONS
    write(selection, "selection")


if __name__ == "__main__":
    run()
