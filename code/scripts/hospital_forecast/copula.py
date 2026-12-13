"""Reorder fixed site forecasts into joint hospital load scenarios and evaluate coincident peaks."""

import argparse
import zlib

import numpy as np
import pandas as pd
from copula_dates import historical_issues
from copula_scores import score_day
from design import DATES, load
from scipy.special import ndtri
from scipy.stats import rankdata
from spatial import LEVELS

MODELS = ["chronos2_load", "t0gamma_load", "timestral_load"]
MEMBERS = 64
HALFHOURS = 48
SHRINKAGE = 0.10


def pack(keys, grid, a, levels=LEVELS):
    """Align predictions and original target readings on complete civil-day axes."""
    if grid.shape != (len(keys), 50, len(levels)):
        raise ValueError("Forecast grid differs from the issue manifest")
    good = keys.n.eq(HALFHOURS).to_numpy()
    keys = keys.loc[good].copy()
    dates, day = np.unique(keys.day.to_numpy(), return_inverse=True)
    sites = keys.j.to_numpy()
    nsites = a["y"].shape[1]
    truth = np.full((len(dates), HALFHOURS, nsites), np.nan, dtype="float32")
    curves = np.full((*truth.shape, len(levels)), np.nan, dtype="float32")
    pos = keys["first"].to_numpy()[:, None] + np.arange(HALFHOURS)
    truth[day, :, sites] = a["y"][pos, sites[:, None]]
    curves[day, :, sites, :] = grid[good, :HALFHOURS]
    if not np.all(np.isfinite(curves[day, :, sites, :])) or np.any(
        np.diff(curves[day, :, sites, :], axis=-1) < 0
    ):
        raise ValueError("Missing or crossed forecast quantiles")
    return dates, truth, curves


def error_ranks(y, q, scale):
    """Normal scores of standardized forecast errors, ranked within site and civil half-hour."""
    median = q[..., 6]
    spread = np.where(y >= median, q[..., 11] - median, median - q[..., 1])
    residual = (y - median) / np.maximum(0.01 * scale, spread)
    n = np.isfinite(residual).sum(axis=0)
    ranks = rankdata(residual, axis=0, nan_policy="omit")
    return ndtri((ranks - 0.5) / np.maximum(n, 1))


def correlation_factor(x):
    """Pairwise-complete calibration correlations with fixed shrinkage and PSD repair."""
    correlation = pd.DataFrame(x).corr(min_periods=12).fillna(0).to_numpy()
    np.fill_diagonal(correlation, 1.0)
    n = len(correlation)
    corr = (1 - SHRINKAGE) * correlation + SHRINKAGE * np.eye(n)
    val, vec = np.linalg.eigh(corr)
    cov = (vec * np.maximum(val, 1.0e-6)) @ vec.T
    sd = np.sqrt(np.diag(cov))
    return np.linalg.cholesky(cov / np.outer(sd, sd))


def order(z):
    sequence = np.argsort(z, axis=0, kind="stable")
    ranks = np.empty_like(sequence)
    np.put_along_axis(ranks, sequence, np.arange(len(z))[:, None, None], axis=0)
    return ranks


def grids(q, members, levels=LEVELS):
    p = (np.arange(members) + 0.5) / members
    lower = np.clip(np.searchsorted(levels, p) - 1, 0, len(levels) - 2)
    weight = np.clip((p - levels[lower]) / (levels[lower + 1] - levels[lower]), 0, 1)
    result = q[..., lower] * (1 - weight) + q[..., lower + 1] * weight
    return np.moveaxis(result, -1, 0)


def independent_paths(coupled, rng):
    # Reassign complete site trajectories to members. Repeatable member permutations
    # preserve each individual site's set of paths, including its peak distribution.
    m, _, sites = coupled.shape
    perm = np.argsort(rng.random((m, 1, sites)), axis=0)
    return np.take_along_axis(coupled, perm, axis=0)


class Copulas:
    def __init__(self, z):
        d, t, s = z.shape
        self.spatial = correlation_factor(z.reshape(d * t, s))
        self.temporal = correlation_factor(z.transpose(0, 2, 1).reshape(d * s, t))
        self.history = z[np.isfinite(z).all(axis=(1, 2))]
        if not len(self.history):
            raise ValueError("No complete empirical template")

    def ranks(self, rng, members):
        t, s = len(self.temporal), len(self.spatial)
        noise = rng.standard_normal((members, t, s))
        yield "iid", order(noise)
        gaussian = (self.temporal @ noise) @ self.spatial.T
        # A shared member-wise scale gives a t copula jointly over sites and leads.
        student = gaussian / np.sqrt(rng.chisquare(4, size=(members, 1, 1)) / 4)
        donor_count = len(self.history)
        ids = np.concatenate(
            [
                rng.permutation(donor_count)
                for _ in range((members + donor_count - 1) // donor_count)
            ]
        )[:members]
        empirical = self.history[ids]
        # Randomize ties or replicated donor dates within each site-slot only.
        empirical = empirical + rng.uniform(-1.0e-8, 1.0e-8, empirical.shape)
        for family, z in [("gaussian", gaussian), ("student", student), ("empirical", empirical)]:
            rank = order(z)
            yield family + "_time", independent_paths(rank, rng)
            yield family, rank


def groups(roster, cal_truth):
    complete = np.isfinite(cal_truth).all(axis=1).sum(axis=0)
    best = []
    for trust, ix in roster.groupby("organisation_name", sort=True).indices.items():
        # Ties are settled by site code, irrespective of test outcomes.
        ranked = sorted(ix, key=lambda i: (-complete[i], str(roster.site.iloc[i])))
        best.append(ranked[0])
        if len(ix) >= 2:
            yield "trust", trust, np.asarray(ix, dtype=int)
    yield "cross_trust", "One preselected site per trust", np.asarray(best, dtype=int)
    yield "full_panel", "All roster sites", np.arange(len(roster))


def evaluate(study, models, members, seed=413, score_fn=None):
    out, k, a = load(study)
    roster = pd.read_csv(out / "roster.csv")
    history = historical_issues(k)
    scheduled = k.split.eq("test") & k.scheduled
    test = k[k.split.eq("test")]
    local = (
        pd.to_datetime(a["utc"], unit="ns", utc=True)
        .tz_convert("Europe/London")
        .tz_localize(None)
        .normalize()
    )
    fit = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scale = np.nanmean(a["y"][fit], axis=0, dtype=np.float64)
    assert np.isfinite(scale).all() and (scale > 0).all()
    assert pd.Timestamp(history.day.max()) + pd.Timedelta(days=1) <= k.loc[
        scheduled, "issue"
    ].min().tz_localize(None)
    scores = []
    support = []
    for model in models:
        historic = np.load(out / "copula_history" / (model + ".npy"), mmap_mode="r")
        days_hist, y_hist, q_hist = pack(history, historic, a)
        z = error_ranks(y_hist, q_hist, scale)
        pred = np.load(out / "distributions" / (model + ".npy"), mmap_mode="r")
        keep = test.scheduled.to_numpy()
        days, y, q = pack(test.loc[keep], pred[keep], a)
        for pool, name, sites in groups(roster, y_hist):
            calib = z[:, :, sites]
            cal_complete = np.isfinite(calib).all(axis=(1, 2))
            observed = np.isfinite(y[:, :, sites]).all(axis=(1, 2))
            if model == models[0]:
                support.append(
                    dict(
                        pool=pool,
                        group=name,
                        sites=len(sites),
                        members=members,
                        selected_calibration_days=history.day.nunique(),
                        calibration_regular_days=len(days_hist),
                        calibration_days=int(cal_complete.sum()),
                        scheduled_days=int(k.loc[scheduled, "day"].nunique()),
                        test_days=int(observed.sum()),
                        site_codes=" ".join(roster.site.iloc[sites].astype(str)),
                    )
                )
            if not np.any(observed) or cal_complete.sum() < 8:
                continue
            copulas = Copulas(calib)
            for i in np.flatnonzero(observed):
                date = pd.Timestamp(days[i])
                # Common random numbers for each marginal rival and both controls.
                rng = np.random.default_rng([seed, zlib.crc32(name.encode()), date.toordinal()])
                marginal = grids(q[i][:, sites], members)
                actual = y[i][:, sites].astype("float64")
                for method, rank in copulas.ranks(rng, members):
                    scenario = np.take_along_axis(marginal, rank, axis=0)
                    if score_fn is None:
                        stats = score_day(scenario, actual, scale[sites])
                    else:
                        stats = score_fn(scenario, actual, scale[sites], q[i][:, sites])
                    scores.append(
                        dict(
                            model=model,
                            pool=pool,
                            group=name,
                            sites=len(sites),
                            day=date,
                            method=method,
                            **stats,
                        )
                    )
        print(study, model, len(scores), flush=True)
    return out, pd.DataFrame(scores), pd.DataFrame(support)


def run(study, sensitivity=False):
    if sensitivity:
        out, scores, support = evaluate(study, ["chronos2_load"], 128, seed=1729)
        out = out / "copula_sensitivity"
        out.mkdir(exist_ok=True)
    else:
        out, scores, support = evaluate(study, MODELS, MEMBERS)
    scores.to_csv(out / "copula_days.csv", index=False)
    support.to_csv(out / "copula_support.csv", index=False)
    from copula_summary import summarize

    summarize(out, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", default=list(DATES))
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Repeat Chronos with 128 members and an independent seed.",
    )
    args = parser.parse_args()
    for study in args.studies:
        run(study, args.sensitivity)
