"""Coherent probabilistic forecasts for meters, sites and trusts (day ahead, Chronos-3 Large).

The hierarchy benchmark (`chronos3_hierarchy.py`) scores a separate distribution at each
level and sums only the medians. Here the distributions themselves add up, in two ways.

**Bottom-up scenario aggregation.** The 103 native quantiles of each meter give 512 values
per half-hour at the midpoint probabilities. A rank template pairs these values into joint
scenarios: a member is one possible day for all meters of a trust. Summing a member over
meters gives its site totals, and over sites its trust total, so every member is coherent.
Quantiles are taken after the summation. The four templates differ only in the pairing:

* ``bu_independent``: independent across meters and half-hours;
* ``bu_meter_paths``: each meter follows the error pattern of its own past day;
* ``bu_site_days``: the meters of a site share a past day, different sites do not;
* ``bu_shared_day``: all meters of the trust share one past day.

**Sample-based reconciliation with MinT-shrink.** The direct forecasts of all nodes (meters,
multi-meter sites and the trust) give joint base scenarios with the shared-day template over
all nodes. Each member is projected onto the coherent subspace, ``S (S'W^-1 S)^-1 S'W^-1``,
where ``W`` is the Schaefer-Strimmer shrinkage covariance of the donor-day median errors of
the same nodes (Wickramasuriya, Athanasopoulos and Hyndman 2019; Panagiotelis et al. 2023).
Meter values below zero are set to zero before the re-summation, which keeps each member
coherent and nonnegative.

The templates are the standardized day-ahead errors of Chronos-3 Large on the frozen donor
days of the trust-peak study (28 to 32 complete pre-test days per trust, see
`epicl_large_donors.py`). A single-meter site is its meter, so it reuses the site replay.
The ``replay`` stage adds the same replay for the 14 meters of the six multi-meter sites and
for the 12 trust totals; run it in the pinned Chronos-3 environment on a free GPU. Run
``score`` in the study environment. All methods face the same 433 trust-days, 512 members
and the marginals of the hierarchy benchmark; the four templates share random numbers.

**National level.** No test date has all 12 trusts complete, so a national-day is a test date
and its total is the sum of all meters of the trusts complete on that date (2 to 11 trusts,
69 dates). It is the sum of the measured trusts, not the NHS national total.
``national-replay`` issues the direct Chronos-3 Large forecast of that sum at all five leads
(native 103 quantiles, and the native maximum head for the daily peak at one day) and the
trust-level day-ahead forecasts on the complete pre-test days from 1 June 2024 to 31 May 2025.
``national`` scores the direct national forecast against the sums of the trust, site and
meter medians at every lead, and at one day the national scenarios: each trust keeps its 512
coherent meter-sum paths (``bu_site_days`` or ``bu_shared_day``), and the trusts are paired
independently, through a Gaussian copula of their standardized daily errors on the pre-test
days (pairwise-complete correlations, nearest correlation matrix), or comonotonically as an
upper bound. Each national-day has equal weight.
"""

import argparse
import json
import zlib
from time import monotonic

import numpy as np
import pandas as pd
from chronos_full_context import LARGE, LARGE_ID, LARGE_REVISION
from windows import OUT

STUDY = OUT / "main"
DONOR = STUDY / "epicl/trust_copula/large_donor_check"
CASES = STUDY / "epicl/trust_copula/cases.csv"
TRUST = STUDY / "chronos3/large_max_context/trust/native"
DEST = LARGE / "hierarchy/probabilistic"
CONTEXT = 32768
MEMBERS = 512
SEED = 413
#: Copulas.ranks family -> method name
BOTTOM_METHODS = {
    "iid": "bu_independent",
    "empirical_time": "bu_meter_paths",
    "empirical": "bu_shared_day",
}
SCENARIO_METHODS = (
    "bu_independent",
    "bu_meter_paths",
    "bu_site_days",
    "bu_shared_day",
    "mint_shrink",
)
SAVED = ("bu_shared_day", "bu_site_days", "mint_shrink")
#: The 13 benchmark levels of the donor replays (spatial.LEVELS, which needs LightGBM).
SHORT_LEVELS = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
NATIONAL = DEST / "national"
LEADS = (1, 2, 3, 7, 14)
#: Pre-test target days for the trust-level errors of the cross-trust copula.
HISTORY = ("2024-06-01", "2025-05-31")
#: The trust paths that the national scenarios combine, and the ways to pair the trusts.
NATIONAL_PATHS = ("bu_site_days", "bu_shared_day")
PAIRINGS = ("independent", "copula", "comonotone")
MIN_PAIR_DAYS = 30


# --------------------------------------------------------------------------------------------
# Hierarchy algebra and scores (pure functions, tested in code/tests)
# --------------------------------------------------------------------------------------------


def summing_matrix(meter_sites):
    """``S`` with rows for the meters, each site with two or more meters, and the trust.

    ``meter_sites`` names the site of each bottom series in order. A single-meter site is
    its meter, so it has no row of its own. Returns ``S`` (nodes x meters) and the
    multi-meter sites in row order."""
    meter_sites = np.asarray(meter_sites)
    names, counts = np.unique(meter_sites, return_counts=True)
    multi = [s for s in pd.unique(meter_sites) if counts[names == s][0] > 1]
    rows = [np.eye(len(meter_sites))]
    rows += [(meter_sites == s).astype(float)[None, :] for s in multi]
    rows.append(np.ones((1, len(meter_sites))))
    return np.vstack(rows), multi


def site_matrix(meter_sites, site_order):
    """0/1 matrix that sums meters (rows) into sites (columns, in ``site_order``)."""
    return (np.asarray(meter_sites)[:, None] == np.asarray(site_order)[None, :]).astype(float)


def mint_projection(S, residuals):
    """``G`` such that ``S G y`` is the MinT-shrink reconciliation of base forecasts ``y``.

    ``residuals`` has one row per past half-hour and one column per node of ``S``. Returns
    ``G`` (meters x nodes) and the shrinkage intensity of the covariance."""
    from sense_energy.experiments.reconciliation import _shrink_cov, projection

    W, lam = _shrink_cov(np.asarray(residuals, dtype=float))
    W = W + 1e-8 * np.trace(W) / len(W) * np.eye(len(W))
    return projection(S, W), lam


def reconcile(base, S, G, floor=0.0):
    """Project joint base scenarios (members, half-hours, nodes) onto the coherent subspace.

    Meter values below ``floor`` are raised to it before the re-summation, so the result
    stays coherent. Returns the coherent node scenarios and the share of changed meter
    values."""
    bottom = base @ G.T
    low = bottom < floor
    return np.maximum(bottom, floor) @ S.T, float(low.mean())


def grouped_paths(ranks, groups, rng):
    """Permute the members of each group of series as a block: the series of one group
    keep their joint past day, different groups become independent."""
    groups = np.asarray(groups)
    out = np.empty_like(ranks)
    for g in pd.unique(groups):
        cols = np.flatnonzero(groups == g)
        out[:, :, cols] = ranks[rng.permutation(len(ranks))][:, :, cols]
    return out


def ensemble_stats(draws, observed):
    """Sums over the half-hours of one day for each series of an equally weighted ensemble.

    ``draws`` has shape (members, half-hours, series) and ``observed`` (half-hours,
    series). CRPS is exact for the empirical distribution. The 80% interval uses the
    order statistics of the joint trust scores (`copula_scores`)."""
    from copula_scores import _empirical_crps

    ordered = np.sort(np.asarray(draws, dtype=float), axis=0)
    y = np.asarray(observed, dtype=float)
    n = len(ordered)
    lo = ordered[(20 * n + 199) // 200 - 1]
    hi = ordered[(180 * n + 199) // 200 - 1]
    return dict(
        energy=y.sum(0),
        abs_error=np.abs(y - np.median(ordered, axis=0)).sum(0),
        hours=np.full(y.shape[1], y.shape[0]),
        crps=_empirical_crps(ordered, y).sum(0),
        coverage80=((lo <= y) & (y <= hi)).sum(0),
        width80=(hi - lo).sum(0),
    )


def exact_stats(q, observed, levels):
    """The same sums from quantile functions ``q`` (half-hours, series, levels): linear
    between the knots and constant beyond them, as in the hierarchy benchmark."""
    from uncertainty import crps

    levels = list(levels)
    t, k = observed.shape
    flat = q.reshape(t * k, len(levels))
    loss = crps(observed.reshape(t * k), flat, levels).reshape(t, k)
    lo, med, hi = (q[..., levels.index(p)] for p in (0.1, 0.5, 0.9))
    return dict(
        energy=observed.sum(0),
        abs_error=np.abs(observed - med).sum(0),
        hours=np.full(k, t),
        crps=loss.sum(0),
        coverage80=((lo <= observed) & (observed <= hi)).sum(0),
        width80=(hi - lo).sum(0),
    )


def daily_error(observed, q, levels):
    """Standardized daily error: observed minus median daily total, divided by the sum of
    the half-hour 80% interval widths. ``observed`` (days, half-hours), ``q`` (days,
    half-hours, levels)."""
    levels = list(levels)
    lo, med, hi = (q[..., levels.index(p)] for p in (0.1, 0.5, 0.9))
    width = np.maximum((hi - lo).sum(axis=1), 1e-9)
    return (observed - med).sum(axis=1) / width


def normal_scores(frame):
    """Normal scores of the ranks within each column; missing values stay missing."""
    from scipy.special import ndtri

    frame = pd.DataFrame(frame, dtype=float)
    return ndtri((frame.rank() - 0.5) / frame.notna().sum())


def pairwise_correlation(scores, min_days=MIN_PAIR_DAYS):
    """Pearson correlation of the columns on the rows that both have, and those row counts.

    A pair with fewer than ``min_days`` common rows gets correlation zero."""
    frame = pd.DataFrame(scores, dtype=float)
    present = frame.notna().to_numpy(dtype=float)
    counts = present.T @ present
    corr = frame.corr(min_periods=min_days).to_numpy()
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    return corr, counts.astype(int)


def nearest_correlation(matrix, iterations=200, tol=1e-12, floor=1e-6):
    """Nearest correlation matrix in the Frobenius norm (Higham 2002, alternating projections),
    with a small eigenvalue floor so that its Cholesky factor exists."""
    a = np.asarray(matrix, dtype=float)
    a = (a + a.T) / 2
    y, correction = a.copy(), np.zeros_like(a)
    for _ in range(iterations):
        r = y - correction
        values, vectors = np.linalg.eigh(r)
        x = (vectors * np.maximum(values, 0)) @ vectors.T
        correction = x - r
        new = x.copy()
        np.fill_diagonal(new, 1.0)
        done = np.linalg.norm(new - y) <= tol * max(np.linalg.norm(y), 1.0)
        y = new
        if done:
            break
    values, vectors = np.linalg.eigh((y + y.T) / 2)
    y = (vectors * np.maximum(values, floor)) @ vectors.T
    d = np.sqrt(np.diag(y))
    return y / np.outer(d, d)


def pair_paths(paths, draws):
    """Pair whole trust paths through the ranks of ``draws`` (members, trusts).

    ``paths`` lists one (members, half-hours) array for each trust. Each trust's paths are
    sorted by their daily total; the member with the k-th smallest draw of that trust gets
    its k-th smallest path. Every trust keeps its own set of paths. Returns (members,
    half-hours, trusts)."""
    draws = np.asarray(draws, dtype=float)
    out = []
    for k, p in enumerate(paths):
        by_total = np.argsort(p.sum(axis=1), kind="stable")
        rank = np.argsort(np.argsort(draws[:, k], kind="stable"), kind="stable")
        out.append(p[by_total[rank]])
    return np.stack(out, axis=-1)


def interval_sides(draws, observed):
    """Shares of readings below and above the 80% interval of an equally weighted ensemble
    (members first), with the order statistics of `ensemble_stats`."""
    ordered = np.sort(np.asarray(draws, dtype=float), axis=0)
    n = len(ordered)
    lo = ordered[(20 * n + 199) // 200 - 1]
    hi = ordered[(180 * n + 199) // 200 - 1]
    y = np.asarray(observed, dtype=float)
    return float(np.mean(y < lo)), float(np.mean(y > hi))


def pairing_draws(normals, correlation):
    """Draws (members, trusts) for the three pairings from the same standard normals."""
    normals = np.asarray(normals, dtype=float)
    return {
        "independent": normals,
        "copula": normals @ np.linalg.cholesky(correlation).T,
        "comonotone": np.repeat(normals[:, :1], normals.shape[1], axis=1),
    }


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


def trust_ids():
    pairs = pd.read_csv(CASES)[["trust_id", "group"]].drop_duplicates()
    assert pairs.trust_id.is_unique and pairs.group.is_unique and len(pairs) == 12
    return pairs.set_index("group").trust_id


def trust_history(sites, arrays):
    """Summed causal site histories of each trust's fixed roster, as in the test replay."""
    js = sites[["group", "j"]].drop_duplicates().groupby("group", sort=True).j
    groups = [group for group, _ in js]
    columns = [arrays["hist"][:, members.to_numpy()].sum(axis=1, dtype=float) for _, members in js]
    return groups, np.column_stack(columns).astype("float32")


def donor_windows():
    """One forecast window per trust and donor day; it is the same for all sites."""
    donors = pd.read_parquet(DONOR / "donors.parquet")
    windows = donors[["trust_id", "day", "first", "last", "n"]].drop_duplicates()
    if windows.duplicated(["trust_id", "day"]).any() or not windows.n.eq(48).all():
        raise ValueError("Donor windows differ between the sites of a trust-day")
    return donors, windows.sort_values(["trust_id", "day"]).reset_index(drop=True)


def replay_keys(sites, meters, raw):
    """Donor-day keys for the meters of the multi-meter sites and for the trust totals."""
    ids = trust_ids()
    _, windows = donor_windows()
    windows["group"] = windows.trust_id.map(dict(zip(ids.to_numpy(), ids.index, strict=True)))
    multi = meters.loc[meters.meters_per_site.gt(1), ["group", "site", "j"]].drop_duplicates()
    meter_keys = windows.merge(multi, on="group").assign(level="meter")
    meter_keys["first_observed"] = np.isfinite(raw).argmax(axis=0)[meter_keys.j]
    groups = sorted(sites.group.unique())
    trust_keys = windows.assign(
        level="trust", site="", j=pd.Index(groups).get_indexer(windows.group), first_observed=0
    )
    keys = pd.concat([meter_keys, trust_keys], ignore_index=True)
    keys = keys.sort_values(["level", "group", "j", "day"]).reset_index(drop=True)
    return keys.assign(row=np.arange(len(keys)))


def national_rosters(joint):
    """The trusts complete on each test date, in sorted order: one national-day per date."""
    return joint.groupby("day", sort=True).group.agg(lambda s: tuple(sorted(s)))


def national_keys(sites, rosters):
    """One forecast window per national-day; all sites of a date share it."""
    windows = sites.groupby("day", sort=True)[["first", "last", "n"]].agg(["min", "max"])
    for col in ("first", "last", "n"):
        if not windows[(col, "min")].eq(windows[(col, "max")]).all():
            raise ValueError(f"Sites of a national-day differ in {col}")
    keys = pd.DataFrame(
        {col: windows[(col, "min")].to_numpy() for col in ("first", "last", "n")},
        index=windows.index,
    ).loc[rosters.index]
    if not keys.n.eq(48).all():
        raise ValueError("A national-day lacks 48 half-hours")
    return keys.reset_index(names="day").assign(j=np.arange(len(keys)))


def national_history(sites, arrays, rosters):
    """Causal history of each national-day's total: the summed site histories of its trusts."""
    columns = []
    for day in rosters.index:
        js = np.unique(sites.loc[sites.day.eq(day), "j"].to_numpy())
        columns.append(arrays["hist"][:, js].sum(axis=1, dtype=float))
    return np.column_stack(columns).astype("float32")


def history_keys(sites, meters, raw, arrays):
    """Pre-test trust-days for the cross-trust copula: every local day in ``HISTORY`` with
    48 half-hours on which all meters and sites of the trust's fixed roster have original
    readings. The forecast is issued at 16:30 local time on the day before."""
    from horizon_design import TZ

    utc = pd.to_datetime(arrays["utc"], unit="ns", utc=True)
    civil = utc.tz_convert(TZ).tz_localize(None).normalize()
    groups = sorted(sites.group.unique())
    meter_cols = {g: np.unique(f.j.to_numpy()) for g, f in meters.groupby("group")}
    site_cols = {g: np.unique(f.j.to_numpy()) for g, f in sites.groupby("group")}
    rows = []
    for day in pd.date_range(*HISTORY):
        slots = np.flatnonzero(civil == day)
        if len(slots) != 48:
            continue
        issue = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=16, minutes=30)).tz_localize(TZ)
        last = utc.get_indexer([issue.tz_convert("UTC") - pd.Timedelta(minutes=30)])[0]
        if last < 0:
            raise ValueError(f"No issue slot for {day.date()}")
        for j, group in enumerate(groups):
            if (
                np.isfinite(raw[slots][:, meter_cols[group]]).all()
                and np.isfinite(arrays["y"][slots][:, site_cols[group]]).all()
            ):
                rows.append((group, j, day, slots[0], last, 48))
    keys = pd.DataFrame(rows, columns=["group", "j", "day", "first", "last", "n"])
    return keys.sort_values(["j", "day"]).reset_index(drop=True).assign(row=lambda k: k.index)


# --------------------------------------------------------------------------------------------
# Stage 1: Chronos-3 Large on the donor days (pinned model environment, one GPU)
# --------------------------------------------------------------------------------------------


def replay(batch_size):
    import torch
    from chronos3_forecast import forecast
    from chronos3_hierarchy import inputs
    from chronos_full_context import load_model

    _, sites, meters, raw, meter_hist, arrays = inputs(1)
    keys = replay_keys(sites, meters, raw)
    groups, trust_hist = trust_history(sites, arrays)
    model = load_model("large")
    assert model.model_context_length == CONTEXT
    horizon = int((keys["first"] + keys.n - keys["last"] - 1).max())
    grid = np.empty((len(keys), 50, len(SHORT_LEVELS)), dtype="float32")
    start = monotonic()
    for level, history in (("meter", meter_hist.copy()), ("trust", trust_hist)):
        part = keys.loc[keys.level.eq(level)]
        if level == "meter":
            # As in the site donor replay: no inputs before a meter's first original reading.
            for j, first in part[["j", "first_observed"]].drop_duplicates().itertuples(index=False):
                history[:first, j] = np.nan
        q = forecast(
            model,
            part,
            {"hist": history},
            CONTEXT,
            batch_size,
            horizon=horizon,
            levels=list(SHORT_LEVELS),
        )
        if not (np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()):
            raise ValueError(f"Invalid {level} donor forecasts")
        grid[part.index] = np.maximum(q, 0)
        print(f"{level}: {len(part)} donor forecasts, {monotonic() - start:.0f} s", flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    keys.to_parquet(DEST / "donor_keys.parquet", index=False)
    temp = DEST / "donor_forecasts.tmp.npz"
    np.savez(temp, row=keys.row.to_numpy(), forecast=grid, levels=np.asarray(SHORT_LEVELS))
    temp.replace(DEST / "donor_forecasts.npz")
    meta = dict(
        model=LARGE_ID,
        revision=LARGE_REVISION,
        context=CONTEXT,
        native_horizon=horizon,
        dtype="bfloat16",
        batch_size=batch_size,
        cross_learning=False,
        torch=torch.__version__,
        meter_forecasts=int(keys.level.eq("meter").sum()),
        trust_forecasts=int(keys.level.eq("trust").sum()),
        donor_days=int(keys.day.nunique()),
        trust_order=groups,
    )
    (DEST / "replay.json").write_text(json.dumps(meta, indent=2) + "\n")


def _windows(history, keys, context):
    """Model inputs: the last ``context`` half-hours before each issue, NaN before the panel."""
    steps = keys["last"].to_numpy()[:, None] + np.arange(1 - context, 1)
    out = history[steps.clip(min=0), keys.j.to_numpy()[:, None]].astype("float32")
    out[steps < 0] = np.nan
    return out


def national_replay(batch_size):
    import torch
    from chronos3_forecast import forecast
    from chronos3_hierarchy import inputs
    from chronos_full_context import load_model

    model = load_model("large")
    assert model.model_context_length == CONTEXT
    levels = list(model.quantiles)
    NATIONAL.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    counts = {}
    for lead in LEADS:
        joint, sites, _, _, _, arrays = inputs(lead)
        rosters = national_rosters(joint)
        keys = national_keys(sites, rosters)
        history = national_history(sites, arrays, rosters)
        horizon = int((keys["first"] + keys.n - keys["last"] - 1).max())
        q = forecast(
            model,
            keys,
            {"hist": history},
            CONTEXT,
            batch_size,
            horizon=horizon,
            levels=levels,
            sort=False,
        )[:, :48]
        if not np.isfinite(q).all():
            raise ValueError(f"Missing national forecast values at lead {lead}")
        out = dict(
            day=keys.day.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
            first=keys["first"].to_numpy(),
            last=keys["last"].to_numpy(),
            trusts=np.asarray([len(r) for r in rosters]),
            levels=np.asarray(levels),
            raw=q,
            quantiles=np.maximum(np.sort(q, axis=-1), 0),
        )
        if lead == 1:
            # The native maximum head over the 48 target half-hours, as for the trust peaks.
            offset = (keys["first"] - keys["last"] - 1).to_numpy()
            if len(set(offset)) != 1:
                raise ValueError("National-days differ in their target offset")
            begin, stop = int(offset[0]), int(offset[0]) + 48
            inputs_ = _windows(history, keys, CONTEXT)
            peaks = np.empty((len(keys), len(levels)), dtype="float32")
            for i in range(0, len(keys), batch_size):
                with torch.inference_mode():
                    values, _ = model.predict_quantiles(
                        inputs_[i : i + batch_size, None, :],
                        prediction_length=stop,
                        quantile_levels=levels,
                        context_length=CONTEXT,
                        batch_size=batch_size,
                        cross_learning=False,
                        aggregation="max",
                        aggregation_indices=list(range(begin, stop)),
                    )
                peaks[i : i + batch_size] = (
                    torch.stack([x[0, 0] for x in values]).float().cpu().numpy()
                )
            if not np.isfinite(peaks).all():
                raise ValueError("Missing national peak forecast values")
            out.update(peak_raw=peaks, peak_quantiles=np.maximum(np.sort(peaks, axis=-1), 0))
        temp = NATIONAL / f"direct_d{lead:02d}.tmp.npz"
        np.savez(temp, **out)
        temp.replace(NATIONAL / f"direct_d{lead:02d}.npz")
        counts[f"direct_d{lead:02d}"] = len(keys)
        print(f"national D{lead}: {len(keys)} forecasts, {monotonic() - start:.0f} s", flush=True)

    # Trust-level day-ahead forecasts on the pre-test days, for the cross-trust copula.
    _, sites, meters, raw, _, arrays = inputs(1)
    hkeys = history_keys(sites, meters, raw, arrays)
    groups, trust_hist = trust_history(sites, arrays)
    np.testing.assert_array_equal(groups, sorted(sites.group.unique()))
    horizon = int((hkeys["first"] + hkeys.n - hkeys["last"] - 1).max())
    q = forecast(
        model,
        hkeys,
        {"hist": trust_hist},
        CONTEXT,
        2 * batch_size,
        horizon=horizon,
        levels=list(SHORT_LEVELS),
    )[:, :48]
    if not (np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()):
        raise ValueError("Invalid trust history forecasts")
    hkeys.to_parquet(NATIONAL / "trust_history_keys.parquet", index=False)
    temp = NATIONAL / "trust_history_forecasts.tmp.npz"
    np.savez(temp, row=hkeys.row.to_numpy(), forecast=np.maximum(q, 0), levels=SHORT_LEVELS)
    temp.replace(NATIONAL / "trust_history_forecasts.npz")
    counts["trust_history"] = len(hkeys)
    print(f"trust history: {len(hkeys)} forecasts, {monotonic() - start:.0f} s", flush=True)
    meta = dict(
        model=LARGE_ID,
        revision=LARGE_REVISION,
        context=CONTEXT,
        dtype="bfloat16",
        batch_size=batch_size,
        cross_learning=False,
        torch=torch.__version__,
        native_levels=len(levels),
        history_days=list(HISTORY),
        forecasts=counts,
        seconds=round(monotonic() - start),
    )
    (NATIONAL / "replay.json").write_text(json.dumps(meta, indent=2) + "\n")


# --------------------------------------------------------------------------------------------
# Stage 2: build and score the coherent forecasts (study environment)
# --------------------------------------------------------------------------------------------


def templates(group, nodes, windows, donors, site_grid, keys, grid, raw, arrays):
    """Donor-day actuals (days, 48, nodes) and 13-level forecasts for all nodes of a trust.

    ``nodes`` lists (kind, column) pairs: ("meter", meter column), ("site", site column) or
    ("trust", trust index). A single-meter site is passed as its site column."""
    days = windows.day.to_numpy()
    steps = windows["first"].to_numpy()[:, None] + np.arange(48)
    by_site = donors.set_index(["day", "j"]).row
    by_key = keys.set_index(["level", "group", "j", "day"]).row
    y = np.full((len(days), 48, len(nodes)), np.nan)
    q = np.full((len(days), 48, len(nodes), len(SHORT_LEVELS)), np.nan)
    for col, (kind, j) in enumerate(nodes):
        if kind == "site":
            rows = by_site.loc[pd.MultiIndex.from_arrays([days, np.full(len(days), j)])].to_numpy()
            y[:, :, col], q[:, :, col] = arrays["y"][steps, j], site_grid[rows, :48]
        else:
            rows = by_key.loc[[(kind, group, j, d) for d in days]].to_numpy()
            q[:, :, col] = grid[rows, :48]
            y[:, :, col] = raw[steps, j] if kind == "meter" else np.nan
    complete = np.isfinite(q).all(axis=(1, 2, 3))
    return y, q, complete


def training_scales(raw, arrays):
    """Training-period mean half-hour import of every meter and site."""
    from design import DATES
    from verification_examples import training_meter

    local, train, _ = training_meter(arrays)
    civil = local.tz_localize(None).normalize()
    keep = (civil >= DATES["main"][0]) & (civil <= DATES["main"][1])
    return np.nanmean(raw[keep], axis=0), np.nanmean(train, axis=0)


def score(members=MEMBERS):
    from chronos3_hierarchy import CONTEXT as HIERARCHY_CONTEXT
    from chronos3_hierarchy import inputs, node_grids, paired_interval, summarize
    from copula import Copulas, error_ranks, grids
    from copula_scores import score_day
    from design import DATES
    from epicl_matched_donors import path_energy
    from horizon_comparisons import intervals
    from spatial import LEVELS
    from uncertainty import crps

    np.testing.assert_array_equal(LEVELS, SHORT_LEVELS)
    joint, sites, meters, raw, _, arrays = inputs(1)
    grid_all = node_grids(1, joint, sites, meters, HIERARCHY_CONTEXT, native=True)
    with np.load(LARGE.parent / "native/d01/large_c32768.npz") as archive:
        levels = np.asarray(archive["levels"], dtype=float)
    lv = list(levels)
    p10, p50, p90 = (lv.index(p) for p in (0.1, 0.5, 0.9))
    peak_q = np.load(TRUST / "native_peak_quantiles.npy")
    peak_cases = pd.read_parquet(TRUST / "cases.parquet")
    np.testing.assert_array_equal(
        peak_cases[["group", "day"]].astype(str).to_numpy(),
        joint[["group", "day"]].astype(str).to_numpy(),
    )
    donors, windows = donor_windows()
    with np.load(DONOR / "historical_large.npz") as a:
        np.testing.assert_array_equal(a["row"], donors.row)
        site_grid = a["forecast"]
    keys = pd.read_parquet(DEST / "donor_keys.parquet")
    with np.load(DEST / "donor_forecasts.npz") as a:
        np.testing.assert_array_equal(a["row"], keys.row)
        donor_grid = a["forecast"]
    meter_scale, site_scale = training_scales(raw, arrays)
    ids = trust_ids()
    groups_sorted = sorted(sites.group.unique())
    site_col = sites[["site", "j"]].drop_duplicates().set_index("site").j
    meters = meters.reset_index(names="pos")
    sites = sites.reset_index(names="pos")

    node_rows, trust_rows, coherence, settings = [], [], [], {}
    saved_trust = {
        m: np.full((len(joint), 48, len(SHORT_LEVELS)), np.nan, "float32") for m in SAVED
    }
    saved_paths = {m: np.full((len(joint), members, 48), np.nan, "float32") for m in SAVED}
    saved_sites = {
        m: np.full((len(sites), 48, len(SHORT_LEVELS)), np.nan, "float32") for m in SAVED
    }
    for group, cases in joint.groupby("group", sort=True):
        tm = meters.loc[meters.group.eq(group)]
        roster = tm.loc[tm.day.eq(tm.day.min())].sort_values(["site_row", "j"])
        meter_ids, meter_sites = roster.j.to_numpy(), roster.site.to_numpy()
        site_order = list(pd.unique(meter_sites))
        S, multi = summing_matrix(meter_sites)
        A = site_matrix(meter_sites, site_order)
        m = len(meter_ids)
        nodes = [
            ("meter", j) if s in multi else ("site", site_col[s])
            for j, s in zip(meter_ids, meter_sites, strict=True)
        ]
        nodes += [("site", site_col[s]) for s in multi] + [("trust", groups_sorted.index(group))]
        w = windows.loc[windows.trust_id.eq(ids[group])].sort_values("day")
        y_d, q_d, complete = templates(
            group,
            nodes,
            w,
            donors.loc[donors.trust_id.eq(ids[group])],
            site_grid,
            keys,
            donor_grid,
            raw,
            arrays,
        )
        y_d[:, :, -1] = y_d[:, :, :m].sum(axis=2)  # the trust total is the sum of its meters
        keep = complete & np.isfinite(y_d).all(axis=(1, 2))
        if keep.sum() < 8:
            raise ValueError(f"Too few complete donor days for {group}")
        scale = np.concatenate(
            [
                meter_scale[meter_ids],
                site_scale[[site_col[s] for s in multi]],
                [site_scale[[site_col[s] for s in site_order]].sum()],
            ]
        )
        np.testing.assert_allclose(
            y_d[keep][..., :m] @ S[m:].T, y_d[keep][..., m:], rtol=1e-5, atol=1e-3
        )
        z = error_ranks(y_d[keep], q_d[keep], scale)
        bottom_copula, all_copula = Copulas(z[:, :, :m]), Copulas(z)
        residuals = (y_d[keep] - q_d[keep][..., 6]).reshape(-1, len(nodes))
        G, lam = mint_projection(S, residuals)
        site_scales = site_scale[[site_col[s] for s in site_order]]
        unit = site_scales.sum()
        clipped = []
        for case, row in cases.iterrows():
            day = row.day
            mday = (
                meters.loc[meters.group.eq(group) & meters.day.eq(day)]
                .set_index("j")
                .loc[meter_ids]
            )
            sday = (
                sites.loc[sites.group.eq(group) & sites.day.eq(day)]
                .set_index("site")
                .loc[site_order]
            )
            steps = int(sday["first"].iloc[0]) + np.arange(48)
            m_actual = raw[steps[:, None], meter_ids[None, :]].astype(float)
            s_actual = arrays["y"][steps[:, None], sday.j.to_numpy()[None, :]].astype(float)
            t_actual = s_actual.sum(axis=1)
            np.testing.assert_allclose(m_actual @ A, s_actual, rtol=2e-6, atol=1e-6)
            mq = np.moveaxis(grid_all["meter"][mday.pos.to_numpy()], 0, 1)  # 48 x meters x K
            sq = np.moveaxis(grid_all["site"][sday.pos.to_numpy()], 0, 1)  # 48 x sites x K
            tq = grid_all["trust"][case][:, None, :]  # 48 x 1 x K
            margin_m = grids(mq, members, levels)  # members x 48 x meters
            margin_s = grids(sq, members, levels)
            margin_t = grids(tq, members, levels)
            multi_cols = [site_order.index(s) for s in multi]
            margin_all = np.concatenate([margin_m, margin_s[:, :, multi_cols], margin_t], axis=2)
            stamp = [zlib.crc32(group.encode()), pd.Timestamp(day).toordinal()]
            ranks = {
                BOTTOM_METHODS[family]: rank
                for family, rank in bottom_copula.ranks(
                    np.random.default_rng([SEED, *stamp]), members
                )
                if family in BOTTOM_METHODS
            }
            ranks["bu_site_days"] = grouped_paths(
                ranks["bu_shared_day"], meter_sites, np.random.default_rng([SEED + 1, *stamp])
            )
            scenarios = {
                method: np.take_along_axis(margin_m, r, axis=0) for method, r in ranks.items()
            }
            base_rank = dict(all_copula.ranks(np.random.default_rng([SEED + 2, *stamp]), members))[
                "empirical"
            ]
            coherent, share = reconcile(np.take_along_axis(margin_all, base_rank, axis=0), S, G)
            scenarios["mint_shrink"] = coherent[:, :, :m]
            clipped.append(share)

            names = {
                "meter": meter_ids.astype(str),
                "site": np.asarray(site_order, dtype=str),
                "trust": np.asarray([group]),
            }
            observed = {"meter": m_actual, "site": s_actual, "trust": t_actual[:, None]}
            direct = {
                "direct_exact": {
                    "meter": exact_stats(mq, m_actual, levels),
                    "site": exact_stats(sq, s_actual, levels),
                    "trust": exact_stats(tq, t_actual[:, None], levels),
                },
                "direct": {
                    "meter": ensemble_stats(margin_m, m_actual),
                    "site": ensemble_stats(margin_s, s_actual),
                    "trust": ensemble_stats(margin_t, t_actual[:, None]),
                },
            }
            for method in SCENARIO_METHODS:
                bottom = scenarios[method]
                site_paths = bottom @ A
                total = site_paths.sum(axis=2)
                draws = {"meter": bottom, "site": site_paths, "trust": total[:, :, None]}
                direct[method] = {
                    level: ensemble_stats(draws[level], observed[level]) for level in draws
                }
                joint_scores = score_day(site_paths, s_actual, site_scales)
                joint_scores.update(
                    path_energy=path_energy(total, t_actual, unit),
                    peak_mae_kwh=abs(np.median(total.max(axis=1)) - t_actual.max()),
                )
                trust_rows.append(dict(group=group, day=day, method=method, **joint_scores))
                if method in SAVED:
                    saved_trust[method][case] = np.quantile(
                        total, SHORT_LEVELS, axis=0, method="hazen"
                    ).T
                    saved_paths[method][case] = total
                    saved_sites[method][sday.pos.to_numpy()] = np.moveaxis(
                        np.quantile(site_paths, SHORT_LEVELS, axis=0, method="hazen"), 0, -1
                    ).transpose(1, 0, 2)
            for method, by_level in direct.items():
                for level, stats in by_level.items():
                    node_rows.append(
                        pd.DataFrame(
                            dict(day=day, node=names[level], level=level, method=method, **stats)
                        )
                    )
            pred, peak = peak_q[case], t_actual.max()
            loss = crps(np.array([peak]), pred[None, :], lv)[0]
            trust_rows.append(
                dict(
                    group=group,
                    day=day,
                    method="direct_peak",
                    peak_crps_kwh=loss,
                    peak_ncrps=100 * loss / unit,
                    peak_mae_kwh=abs(peak - pred[p50]),
                    peak_width80_kwh=pred[p90] - pred[p10],
                    peak_coverage80=float(pred[p10] <= peak <= pred[p90]),
                )
            )
            # Quantiles after summing against summed quantiles, on the same meter marginals.
            row_c = dict(
                group=group,
                day=day,
                trust_mean_kwh=float(t_actual.mean()),
                direct_median_gap_kwh=float(
                    np.abs(tq[:, 0, p50] - sq[:, :, p50].sum(axis=1)).mean()
                ),
            )
            for name, p in (("q10", p10), ("q50", p50), ("q90", p90)):
                row_c[f"summed_meter_{name}_kwh"] = float(mq[:, :, p].sum(axis=1).mean())
                for method in ("bu_independent", "bu_shared_day"):
                    total = scenarios[method].sum(axis=2)
                    row_c[f"{method}_{name}_kwh"] = float(
                        np.quantile(total, levels[p], axis=0, method="hazen").mean()
                    )
            coherence.append(row_c)
        settings[group] = dict(
            meters=m,
            sites=len(site_order),
            multi_meter_sites=len(multi),
            donor_days=int(keep.sum()),
            trust_days=len(cases),
            shrinkage=lam,
            meter_values_set_to_zero=float(np.mean(clipped)),
        )
        print(f"{group}: {len(cases)} trust-days, {m} meters, shrinkage {lam:.3f}", flush=True)

    DEST.mkdir(parents=True, exist_ok=True)
    nodes_all = pd.concat(node_rows, ignore_index=True)
    nodes_all.to_parquet(DEST / "node_days.parquet", index=False)
    records, summaries, pairs = {}, [], []
    for (level, method), frame in nodes_all.groupby(["level", "method"], sort=True):
        records[(level, method)] = frame.sort_values(["day", "node"]).reset_index(drop=True)
        summaries.append(summarize(level, method, records[(level, method)]))
    comparisons = [
        ("bu_shared_day", "direct"),
        ("bu_site_days", "direct"),
        ("bu_independent", "direct"),
        ("mint_shrink", "direct"),
        ("mint_shrink", "bu_shared_day"),
        ("bu_shared_day", "bu_independent"),
        ("bu_meter_paths", "bu_independent"),
        ("bu_site_days", "bu_shared_day"),
        ("bu_meter_paths", "bu_shared_day"),
        ("direct", "direct_exact"),
    ]
    for level in ("meter", "site", "trust"):
        for a_, b_ in comparisons:
            if (level, a_) in records and (level, b_) in records:
                pair = {a_: records[(level, a_)], b_: records[(level, b_)]}
                pairs.append(paired_interval(level, a_, b_, pair, "ncrps"))
    pd.DataFrame(summaries).to_csv(DEST / "scores.csv", index=False)
    pd.DataFrame(pairs).to_csv(DEST / "paired.csv", index=False)

    trust = pd.DataFrame(trust_rows)
    trust.to_parquet(DEST / "trust_days.parquet", index=False)
    anchor = pd.Timestamp(DATES["main"][4])
    metrics = [
        "peak_crps_kwh",
        "peak_ncrps",
        "peak_mae_kwh",
        "peak_width80_kwh",
        "peak_coverage80",
        "aggregate_crps_kwh",
        "aggregate_ncrps",
        "aggregate_coverage80",
        "peak_timing_mae_h",
        "energy_score",
        "path_energy",
    ]
    frames = {
        method: f.set_index(["group", "day"], verify_integrity=True)
        .sort_index()[[c for c in metrics if c in f]]
        .dropna(axis=1)
        for method, f in trust.groupby("method")
    }
    tsum, tpair = [], []
    for method, frame in frames.items():
        tsum.append(intervals(frame, anchor, 14, True, "native").assign(method=method))
        for ref in sorted(
            ({"bu_independent", "bu_shared_day", "direct_peak"} & set(frames)) - {method}
        ):
            cols = frame.columns.intersection(frames[ref].columns)
            tpair.append(
                intervals(frame[cols] - frames[ref][cols], anchor, 14, True, "native").assign(
                    method=method, reference=ref
                )
            )
    pd.concat(tsum).to_csv(DEST / "trust_scores.csv", index=False)
    pd.concat(tpair).to_csv(DEST / "trust_paired.csv", index=False)
    pd.DataFrame(coherence).to_csv(DEST / "coherence.csv", index=False)
    np.savez_compressed(
        DEST / "coherent_quantiles.npz",
        levels=np.asarray(SHORT_LEVELS),
        trust_keys=joint[["group", "day"]].astype(str).to_numpy(),
        site_keys=sites[["group", "day", "site"]].astype(str).to_numpy(),
        **{f"trust_{m}": saved_trust[m] for m in SAVED},
        **{f"site_{m}": saved_sites[m] for m in SAVED},
    )
    np.savez_compressed(DEST / "trust_paths.npz", **saved_paths)
    protocol = dict(
        lead_days=1,
        members=members,
        seed=SEED,
        trust_days=len(joint),
        marginal_levels=len(levels),
        methods=list(SCENARIO_METHODS),
        donor_template=str(DONOR.relative_to(STUDY)),
        trusts=settings,
    )
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2, default=float) + "\n")
    view = pd.DataFrame(summaries)[
        ["level", "method", "ncrps", "ncrps_lo", "ncrps_hi", "coverage80", "nmae"]
    ]
    print(view.round(2).to_string(index=False))
    peaks = pd.concat(tsum)
    print(
        peaks.loc[peaks.metric.isin(["peak_ncrps", "peak_coverage80", "path_energy"])]
        .round(2)
        .to_string(index=False)
    )


# --------------------------------------------------------------------------------------------
# Stage 3: the national level (study environment, after national-replay and score)
# --------------------------------------------------------------------------------------------


def _day_metrics(stats):
    """Scaled scores of one national-day from the sums of `ensemble_stats` or `exact_stats`."""
    energy, hours = float(stats["energy"][0]), float(stats["hours"][0])
    return dict(
        energy_kwh=energy,
        ncrps=100 * float(stats["crps"][0]) / energy,
        nmae=100 * float(stats["abs_error"][0]) / energy,
        crps_kwh=float(stats["crps"][0]) / hours,
        coverage80=float(stats["coverage80"][0]) / hours,
        width80_kwh=float(stats["width80"][0]) / hours,
    )


def national_point(lead):
    """Direct national forecast against the sums of the trust, site and meter medians."""
    from chronos3_hierarchy import CONTEXT as HIERARCHY_CONTEXT
    from chronos3_hierarchy import inputs, node_grids
    from horizon_baselines import seasonal_indices

    joint, sites, meters, raw, _, arrays = inputs(lead)
    rosters = national_rosters(joint)
    keys = national_keys(sites, rosters)
    grid = node_grids(lead, joint, sites, meters, HIERARCHY_CONTEXT, native=True)
    with np.load(LARGE.parent / "native" / f"d{lead:02d}/large_c{HIERARCHY_CONTEXT}.npz") as a:
        levels = np.asarray(a["levels"], dtype=float)
    mid = list(levels).index(0.5)
    with np.load(NATIONAL / f"direct_d{lead:02d}.npz") as a:
        np.testing.assert_array_equal(
            a["day"], keys.day.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10")
        )
        np.testing.assert_allclose(a["levels"], levels)
        q = a["quantiles"].astype(float)
    s_t = sites["first"].to_numpy()[:, None] + np.arange(48)
    s_j = sites.j.to_numpy()[:, None]
    s_actual = arrays["y"][s_t, s_j].astype(float)
    s_week = arrays["hist"][seasonal_indices(s_t, sites["last"].to_numpy()[:, None], 336), s_j]
    m_t = meters["first"].to_numpy()[:, None] + np.arange(48)
    m_actual = raw[m_t, meters.j.to_numpy()[:, None]].astype(float)
    rows = []
    for i, day in enumerate(keys.day):
        s, m, t = (frame.day.eq(day).to_numpy() for frame in (sites, meters, joint))
        y = s_actual[s].sum(axis=0)
        np.testing.assert_allclose(m_actual[m].sum(axis=0), y, rtol=1e-5)
        trust_med = np.asarray(grid["trust"][t], dtype=float)[:, :, mid]
        site_med = grid["site"][s][:, :, mid].astype(float)
        meter_med = grid["meter"][m][:, :, mid].astype(float)
        trust_y = np.stack(
            [s_actual[s & sites.group.eq(g).to_numpy()].sum(axis=0) for g in joint.group[t]]
        )
        medians = {
            "direct": q[i, :, mid],
            "sum_trusts": trust_med.sum(axis=0),
            "sum_sites": site_med.sum(axis=0),
            "sum_meters": meter_med.sum(axis=0),
            "weekly_persistence": s_week[s].sum(axis=0, dtype=float),
        }
        # Absolute errors of the parts before they are added: the base of the cancellation.
        parts = {
            "sum_trusts": np.abs(trust_y - trust_med).sum(),
            "sum_sites": np.abs(s_actual[s] - site_med).sum(),
            "sum_meters": np.abs(m_actual[m] - meter_med).sum(),
        }
        exact = _day_metrics(exact_stats(q[i][:, None, :], y[:, None], levels))
        for method, median in medians.items():
            row = dict(
                lead=lead,
                day=day,
                method=method,
                trusts=len(rosters.iloc[i]),
                sites=int(s.sum()),
                meters=int(m.sum()),
                energy_kwh=float(y.sum()),
                abs_error=float(np.abs(y - median).sum()),
                parts_abs_error=float(parts.get(method, np.nan)),
                nmae=100 * float(np.abs(y - median).sum() / y.sum()),
            )
            if method == "direct":
                np.testing.assert_allclose(row["nmae"], exact["nmae"])
                row.update(
                    {k: exact[k] for k in ("ncrps", "crps_kwh", "coverage80", "width80_kwh")}
                )
            rows.append(row)
    return rows


def cross_trust_correlation(sites, arrays):
    """Correlation of the trusts' standardized daily errors on the complete pre-test days."""
    groups = sorted(sites.group.unique())
    keys = pd.read_parquet(NATIONAL / "trust_history_keys.parquet")
    with np.load(NATIONAL / "trust_history_forecasts.npz") as a:
        np.testing.assert_array_equal(a["row"], keys.row)
        q = a["forecast"][:, :48].astype(float)
    site_cols = {g: np.unique(f.j.to_numpy()) for g, f in sites.groupby("group")}
    steps = keys["first"].to_numpy()[:, None] + np.arange(48)
    observed = np.stack(
        [arrays["y"][steps[i]][:, site_cols[g]].sum(axis=1) for i, g in enumerate(keys.group)]
    ).astype(float)
    if not np.isfinite(observed).all():
        raise ValueError("Incomplete pre-test trust-day")
    keys["error"] = daily_error(observed, q, SHORT_LEVELS)
    table = keys.pivot(index="day", columns="group", values="error").reindex(columns=groups)
    raw_corr, days = pairwise_correlation(normal_scores(table))
    return groups, raw_corr, nearest_correlation(raw_corr), days, table


def national(members=MEMBERS):
    from chronos3_hierarchy import cancellation, inputs
    from copula import grids
    from copula_scores import score_day
    from design import DATES
    from epicl_matched_donors import path_energy
    from horizon_comparisons import intervals
    from uncertainty import crps

    anchor = pd.Timestamp(DATES["main"][4])
    point = pd.DataFrame([row for lead in LEADS for row in national_point(lead)])

    joint, sites, meters, raw, _, arrays = inputs(1)
    groups, raw_corr, corr, pair_days, errors = cross_trust_correlation(sites, arrays)
    _, site_scale = training_scales(raw, arrays)
    site_cols = {g: np.unique(f.j.to_numpy()) for g, f in sites.groupby("group")}
    trust_scale = {g: float(site_scale[site_cols[g]].sum()) for g in groups}
    rosters = national_rosters(joint)
    keys = national_keys(sites, rosters)
    with np.load(NATIONAL / "direct_d01.npz") as a:
        np.testing.assert_array_equal(
            a["day"], keys.day.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10")
        )
        q1, peak_q, levels = a["quantiles"].astype(float), a["peak_quantiles"], a["levels"]
    lv = list(levels)
    p10, p50, p90 = (lv.index(p) for p in (0.1, 0.5, 0.9))
    with np.load(DEST / "trust_paths.npz") as a:
        paths = {m: a[m] for m in NATIONAL_PATHS}
    s_t = sites["first"].to_numpy()[:, None] + np.arange(48)
    s_actual = arrays["y"][s_t, sites.j.to_numpy()[:, None]].astype(float)
    trust_actual = np.stack(
        [
            s_actual[(sites.group.eq(r.group) & sites.day.eq(r.day)).to_numpy()].sum(axis=0)
            for r in joint.itertuples()
        ]
    )
    np.testing.assert_allclose(trust_actual.max(axis=1), joint.peak_actual_kwh, rtol=2e-6)

    rows, saved = [], {}
    names = [f"{source}|{pairing}" for source in NATIONAL_PATHS for pairing in PAIRINGS]
    quantile_store = {n: np.full((len(keys), 48, len(SHORT_LEVELS)), np.nan) for n in names}
    for i, day in enumerate(keys.day):
        cases = np.flatnonzero(joint.day.eq(day).to_numpy())
        cases = cases[np.argsort(joint.group.to_numpy()[cases])]
        roster = list(joint.group.to_numpy()[cases])
        assert tuple(roster) == rosters.iloc[i]
        actual = trust_actual[cases].T
        y = actual.sum(axis=1)
        scales = np.array([trust_scale[g] for g in roster])
        unit = scales.sum()
        index = [groups.index(g) for g in roster]
        normals = np.random.default_rng([SEED + 3, pd.Timestamp(day).toordinal()]).standard_normal(
            (members, len(roster))
        )
        draws = pairing_draws(normals, corr[np.ix_(index, index)])
        base = dict(day=day, trusts=len(roster), unit_kwh=unit, peak_actual_kwh=float(y.max()))
        for source in NATIONAL_PATHS:
            parts = [paths[source][c].astype(float) for c in cases]
            if not all(np.isfinite(p).all() for p in parts):
                raise ValueError(f"Missing {source} trust paths on {day}")
            for pairing, z in draws.items():
                scenarios = pair_paths(parts, z)
                total = scenarios.sum(axis=2)
                day_scores = score_day(scenarios, actual, scales)
                name = f"{source}|{pairing}"
                rows.append(
                    dict(
                        base,
                        method=name,
                        **_day_metrics(ensemble_stats(total[:, :, None], y[:, None])),
                        **{
                            k: day_scores[k]
                            for k in (
                                "peak_crps_kwh",
                                "peak_ncrps",
                                "peak_coverage80",
                                "peak_width80_kwh",
                                "peak_timing_mae_h",
                                "energy_score",
                            )
                        },
                        peak_mae_kwh=abs(float(np.median(total.max(axis=1))) - float(y.max())),
                        # Observed peak minus the median scenario peak, and the share of
                        # scenario peaks below the observed peak (its rank).
                        below_coverage80=interval_sides(total, y)[0],
                        above_coverage80=interval_sides(total, y)[1],
                        peak_bias_kwh=float(y.max()) - float(np.median(total.max(axis=1))),
                        peak_rank=float(np.mean(total.max(axis=1) < y.max())),
                        path_energy=path_energy(total, y, unit),
                    )
                )
                quantile_store[name][i] = np.quantile(total, SHORT_LEVELS, axis=0, method="hazen").T
        rows.append(
            dict(
                base,
                method="direct_exact",
                **_day_metrics(exact_stats(q1[i][:, None], y[:, None], levels)),
                below_coverage80=float(np.mean(y < q1[i][:, p10])),
                above_coverage80=float(np.mean(y > q1[i][:, p90])),
            )
        )
        direct_draws = grids(q1[i][:, None], members, levels)[:, :, 0]
        rows.append(
            dict(
                base,
                method="direct",
                **_day_metrics(ensemble_stats(direct_draws[:, :, None], y[:, None])),
                below_coverage80=interval_sides(direct_draws, y)[0],
                above_coverage80=interval_sides(direct_draws, y)[1],
            )
        )
        pq, peak = peak_q[i].astype(float), float(y.max())
        loss = float(crps(np.array([peak]), pq[None, :], lv)[0])
        rows.append(
            dict(
                base,
                method="direct_peak",
                peak_crps_kwh=loss,
                peak_ncrps=100 * loss / unit,
                peak_mae_kwh=abs(peak - pq[p50]),
                peak_bias_kwh=peak - pq[p50],
                peak_rank=float(np.interp(peak, pq, levels, left=0.0, right=1.0)),
                peak_width80_kwh=pq[p90] - pq[p10],
                peak_coverage80=float(pq[p10] <= peak <= pq[p90]),
            )
        )
        saved.setdefault("actual", []).append(y)
    days = pd.DataFrame(rows).assign(group="national")

    # Trust level: where the observed trust peak fell against the summed scenarios, for all
    # trusts and for the four with the largest demand; and their share of the national total.
    trust_energy = pd.Series(trust_actual.sum(axis=1), index=joint.group.to_numpy())
    largest = list(trust_energy.groupby(level=0).mean().sort_values(ascending=False).index[:4])
    in_largest = joint.group.isin(largest).to_numpy()
    on_national_day = joint.day.isin(keys.day).to_numpy()
    largest_share = (
        100 * trust_energy[in_largest & on_national_day].sum() / trust_energy[on_national_day].sum()
    )
    trust_sides = []
    for source in NATIONAL_PATHS:
        peaks = paths[source].astype(float).max(axis=2)
        for name, mask in (("all", np.ones(len(joint), bool)), ("largest four", in_largest)):
            below, above = interval_sides(peaks[mask].T, trust_actual[mask].max(axis=1))
            trust_sides.append(
                dict(
                    method=source,
                    trusts=name,
                    trust_days=int(mask.sum()),
                    peak_below_pct=100 * below,
                    peak_above_pct=100 * above,
                )
            )
    metrics = [
        "ncrps",
        "nmae",
        "crps_kwh",
        "coverage80",
        "width80_kwh",
        "peak_crps_kwh",
        "peak_ncrps",
        "peak_mae_kwh",
        "peak_width80_kwh",
        "peak_coverage80",
        "below_coverage80",
        "above_coverage80",
        "peak_bias_kwh",
        "peak_above_coverage80",
        "peak_below_coverage80",
        "peak_timing_mae_h",
        "path_energy",
        "energy_score",
    ]
    # Where the observed peak fell: above the 90th or below the 10th scenario percentile.
    days["peak_above_coverage80"] = (
        (days.peak_rank > 0.9).where(days.peak_rank.notna()).astype(float)
    )
    days["peak_below_coverage80"] = (
        (days.peak_rank < 0.1).where(days.peak_rank.notna()).astype(float)
    )
    frames = {
        method: f.set_index(["group", "day"], verify_integrity=True)
        .sort_index()[[c for c in metrics if c in f]]
        .dropna(axis=1, how="all")
        for method, f in days.groupby("method")
    }
    summary = pd.concat(
        [intervals(f, anchor, 14, True, "native").assign(method=m) for m, f in frames.items()]
    )
    comparisons = [
        ("bu_site_days|independent", "direct"),
        ("bu_site_days|copula", "direct"),
        ("bu_site_days|comonotone", "direct"),
        ("bu_shared_day|independent", "direct"),
        ("bu_shared_day|copula", "direct"),
        ("bu_site_days|copula", "bu_site_days|independent"),
        ("bu_site_days|comonotone", "bu_site_days|independent"),
        ("bu_shared_day|copula", "bu_shared_day|independent"),
        ("bu_shared_day|copula", "bu_site_days|copula"),
        ("bu_shared_day|independent", "bu_site_days|independent"),
        ("direct", "direct_exact"),
        ("direct_peak", "bu_site_days|independent"),
        ("direct_peak", "bu_site_days|copula"),
    ]
    paired = []
    for a_, b_ in comparisons:
        cols = frames[a_].columns.intersection(frames[b_].columns)
        diff = frames[a_][cols] - frames[b_][cols]
        paired.append(intervals(diff, anchor, 14, True, "native").assign(method=a_, reference=b_))

    point_frames = {
        key: f.assign(group="national")
        .set_index(["group", "day"], verify_integrity=True)
        .sort_index()[[c for c in ("nmae", "ncrps", "coverage80", "width80_kwh") if c in f]]
        .dropna(axis=1, how="all")
        for key, f in point.groupby(["lead", "method"])
    }
    point_summary, point_paired, cancelled = [], [], []
    for (lead, method), f in point.groupby(["lead", "method"]):
        if method in ("sum_trusts", "sum_sites", "sum_meters"):
            leaf = f[["day", "energy_kwh", "parts_abs_error"]].rename(
                columns={"energy_kwh": "energy", "parts_abs_error": "abs_error"}
            )
            parent = f[["day", "energy_kwh", "abs_error"]].rename(columns={"energy_kwh": "energy"})
            cancelled.append(cancellation(method.removeprefix("sum_"), leaf, parent, lead))
    for (lead, method), f in point_frames.items():
        point_summary.append(
            intervals(f, anchor, 14, True, "native").assign(lead=lead, method=method)
        )
        if method != "direct":
            diff = f[["nmae"]] - point_frames[(lead, "direct")][["nmae"]]
            point_paired.append(
                intervals(diff, anchor, 14, True, "native").assign(
                    lead=lead, method=method, reference="direct"
                )
            )

    NATIONAL.mkdir(parents=True, exist_ok=True)
    days.to_parquet(NATIONAL / "days.parquet", index=False)
    summary.to_csv(NATIONAL / "scores.csv", index=False)
    pd.concat(paired).to_csv(NATIONAL / "paired.csv", index=False)
    point.to_parquet(NATIONAL / "point_days.parquet", index=False)
    pd.concat(point_summary).to_csv(NATIONAL / "point_scores.csv", index=False)
    pd.concat(point_paired).to_csv(NATIONAL / "point_paired.csv", index=False)
    pd.DataFrame(cancelled).to_csv(NATIONAL / "cancellation.csv", index=False)
    pd.DataFrame(trust_sides).to_csv(NATIONAL / "trust_peak_sides.csv", index=False)
    np.savez_compressed(
        NATIONAL / "national_quantiles.npz",
        levels=SHORT_LEVELS,
        day=keys.day.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        actual=np.stack(saved["actual"]),
        **{n.replace("|", "__"): v.astype("float32") for n, v in quantile_store.items()},
    )
    off_diagonal = raw_corr[np.triu_indices(len(groups), 1)]
    supported = pair_days[np.triu_indices(len(groups), 1)] >= MIN_PAIR_DAYS
    copula = dict(
        trusts=len(groups),
        history_days=list(HISTORY),
        trust_days=int(errors.notna().to_numpy().sum()),
        days_per_trust=errors.notna().sum().astype(int).tolist(),
        pairs=int(len(off_diagonal)),
        supported_pairs=int(supported.sum()),
        min_pair_days=int(pair_days[np.triu_indices(len(groups), 1)].min()),
        median_pair_days=float(np.median(pair_days[np.triu_indices(len(groups), 1)])),
        median_correlation=float(np.median(off_diagonal[supported])),
        mean_correlation=float(np.mean(off_diagonal[supported])),
        min_correlation=float(off_diagonal[supported].min()),
        max_correlation=float(off_diagonal[supported].max()),
        max_repair=float(np.abs(corr - raw_corr).max()),
        correlation=corr.round(4).tolist(),
        raw_correlation=raw_corr.round(4).tolist(),
        pair_days=pair_days.tolist(),
    )
    (NATIONAL / "copula.json").write_text(json.dumps(copula, indent=2) + "\n")
    protocol = dict(
        definition=(
            "A national-day is a test date. Its total is the sum of all meters of the trusts "
            "complete on that date; it is not the NHS national total."
        ),
        national_days=len(keys),
        trusts_per_day={
            int(k): int(v) for k, v in rosters.map(len).value_counts().sort_index().items()
        },
        leads=list(LEADS),
        members=members,
        seed=SEED,
        largest_four_trusts_share_pct=float(largest_share),
        trust_paths=list(NATIONAL_PATHS),
        pairings=list(PAIRINGS),
        weights="equal for each national-day; 14-day date blocks for intervals",
        scaling=(
            "half-hour CRPS and MAE: percent of the day's national import; peak CRPS: percent "
            "of the summed training means of the day's sites"
        ),
    )
    (NATIONAL / "protocol.json").write_text(json.dumps(protocol, indent=2, default=int) + "\n")
    view = summary.loc[
        summary.metric.isin(["ncrps", "coverage80", "peak_crps_kwh", "peak_coverage80"])
    ]
    print(view.pivot(index="method", columns="metric", values="change").round(2).to_string())
    pv = pd.concat(point_summary)
    print(
        pv.loc[pv.metric.eq("nmae")].pivot(index="method", columns="lead", values="change").round(2)
    )
    print(json.dumps({k: v for k, v in copula.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "score", "national-replay", "national"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--members", type=int, default=MEMBERS)
    args = parser.parse_args()
    if args.stage == "replay":
        replay(args.batch_size)
    elif args.stage == "national-replay":
        national_replay(args.batch_size)
    elif args.stage == "national":
        national(args.members)
    else:
        score(args.members)
