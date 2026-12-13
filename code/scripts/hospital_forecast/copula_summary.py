"""Equal-group estimates and paired date-block intervals for joint electricity forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd

METHODS = (
    "iid",
    "gaussian_time",
    "gaussian",
    "student_time",
    "student",
    "empirical_time",
    "empirical",
)
PAIRS = (
    ("gaussian", "gaussian_time"),
    ("student", "student_time"),
    ("empirical", "empirical_time"),
    ("gaussian_time", "iid"),
    ("student_time", "iid"),
    ("empirical_time", "iid"),
    ("student", "gaussian"),
    ("empirical", "gaussian"),
    ("gaussian", "iid"),
    ("student", "iid"),
    ("empirical", "iid"),
)
METRICS = (
    "aggregate_ncrps",
    "peak_ncrps",
    "aggregate_crps_kwh",
    "peak_crps_kwh",
    "peak_timing_mae_h",
    "peak_timing_crps_h",
    "energy_score",
    "variogram_score",
    *(
        f"{prefix}_{name}"
        for prefix in ("aggregate", "peak")
        for level in (50, 80, 90)
        for name in (f"coverage{level}", f"width{level}_kwh")
    ),
)
CONTEXT = ("aggregate_mean_kwh", "peak_actual_kwh", "site_scale_sum_kwh")
KEYS = ["pool", "model", "group", "day"]
REPS = 999


def _validate(days):
    required = [*KEYS, "sites", "method", *METRICS, *CONTEXT]
    missing = set(required) - set(days)
    if missing:
        raise ValueError(f"Missing copula score columns {sorted(missing)}")
    frame = days[required].copy()
    frame["day"] = pd.to_datetime(frame.day, errors="raise")
    if frame.empty or frame[[*KEYS, "sites", "method"]].isna().any().any():
        raise ValueError("A complete method, roster and date key is required")
    if not frame.day.eq(frame.day.dt.normalize()).all():
        raise ValueError("Expected local target dates at midnight")
    if set(frame.method) != set(METHODS) or frame.duplicated([*KEYS, "method"]).any():
        raise ValueError("Each method must appear exactly once per forecast group-day")
    sizes = frame.groupby(KEYS, observed=True).size()
    if (sizes != len(METHODS)).any():
        raise ValueError(
            f"Incomplete seven-method support at {sizes[sizes != len(METHODS)].index[0]}"
        )
    rosters = frame.groupby(["pool", "group"], observed=True).sites
    if (rosters.min() != rosters.max()).any() or (frame.sites < 1).any():
        raise ValueError("Site count must be constant within each group's forecast roster")
    # All marginal models may be compared on the exact same group-day rows.
    cases = frame.groupby(["pool", "group", "day"], observed=True)
    if (cases.model.nunique() != frame.model.nunique()).any():
        raise ValueError("Marginal models were evaluated on different group-days")
    if cases[list(CONTEXT)].min().ne(cases[list(CONTEXT)].max()).any().any():
        raise ValueError("Methods must share the same targets and site scale")
    common = [c for c in (*METRICS, *CONTEXT) if c != "variogram_score"]
    if not np.isfinite(frame[common].to_numpy(dtype=float)).all():
        raise ValueError("Scored group-days must contain finite values")
    single = frame.sites.eq(1)
    if (
        not frame.loc[single, "variogram_score"].isna().all()
        or not np.isfinite(frame.loc[~single, "variogram_score"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Variogram scores must be finite exactly for multisite groups")
    coverage = frame[[c for c in METRICS if "coverage" in c]]
    if ((coverage < 0) | (coverage > 1)).any().any():
        raise ValueError("Coverage must be a fraction in [0, 1]")
    return frame


def _paired_rows(part, model, pool, anchor, metrics=METRICS):
    # Each row of values is one common group-day, with all methods present.
    wide = part.pivot(index=["group", "day"], columns="method", values=list(metrics))
    result = []
    for metric in metrics:
        common = wide[metric].loc[:, list(METHODS)].dropna(how="all")
        if common.empty:
            continue
        if not np.isfinite(common.to_numpy(dtype=float)).all():
            raise ValueError(f"{metric} must have matched finite support across all seven methods")
        groups, group_labels = pd.factorize(common.index.get_level_values("group"), sort=True)
        dates = common.index.get_level_values("day")
        block, block_labels = pd.factorize((dates - anchor).days // 14, sort=True)
        n_groups, n_blocks = len(group_labels), len(block_labels)

        # Sum over days within each (14-day block, group, method) cell.
        n = np.zeros((n_blocks, n_groups), dtype=int)
        sums = np.zeros((n_blocks, n_groups, len(METHODS)))
        np.add.at(n, (block, groups), 1)
        np.add.at(sums, (block, groups), common.to_numpy(dtype=float))
        mean = (sums.sum(axis=0) / n.sum(axis=0)[:, None]).mean(axis=0)

        bootstrap = np.empty((0, len(METHODS)))
        if n_blocks >= 4:
            draws = np.random.default_rng(413).multinomial(
                n_blocks, np.full(n_blocks, 1 / n_blocks), size=REPS
            )
            sample_n = draws @ n
            # A replicate is usable only if it represents every group in this estimand.
            complete = np.all(sample_n > 0, axis=1)
            sampled = (draws[complete] @ sums.reshape(n_blocks, -1)).reshape(
                -1, n_groups, len(METHODS)
            )
            bootstrap = (sampled / sample_n[complete, :, None]).mean(axis=1)

        for method, ref in PAIRS:
            i, j = METHODS.index(method), METHODS.index(ref)
            interval = (np.nan, np.nan)
            if len(bootstrap) >= 2:
                interval = np.quantile(bootstrap[:, i] - bootstrap[:, j], [0.025, 0.975])
            result.append(
                dict(
                    pool=pool,
                    model=model,
                    method=method,
                    reference=ref,
                    metric=metric,
                    change=mean[i] - mean[j],
                    lo=interval[0],
                    hi=interval[1],
                    blocks=n_blocks,
                    groups=n_groups,
                    dates=dates.nunique(),
                    group_days=len(common),
                    bootstrap_draws=len(bootstrap),
                )
            )
    return result


def summarize(out, days):
    """Write all scores and paired differences, returning the same two summary tables.

    Every scored group has one vote after averaging over its complete dates.
    The scored group-day set is required to match across all seven methods and
    supplied marginal models. Singleton variograms are excluded from that metric.
    Four occupied 14-day blocks are required for an interval. Calendar block
    boundaries start at the cohort's first scored date. Blocks are resampled
    jointly across groups and methods. The number of replicates retaining every
    group appears explicitly in each contrast.
    """
    frame = _validate(days)
    rows = []
    pairs = []
    for (pool, model), part in frame.groupby(["pool", "model"], sort=True, observed=True):
        support = part.loc[part.method == "iid"]
        counts = dict(
            groups=support.group.nunique(),
            dates=support.day.nunique(),
            group_days=len(support),
            variogram_groups=support.loc[support.sites.gt(1), "group"].nunique(),
            variogram_group_days=int(support.sites.gt(1).sum()),
        )
        by_group = part.groupby(["method", "group"], observed=True)[[*METRICS, *CONTEXT]].mean()
        estimates = by_group.groupby(level="method").mean()
        for method in METHODS:
            rows.append(
                dict(
                    pool=pool,
                    model=model,
                    method=method,
                    **counts,
                    **estimates.loc[method].to_dict(),
                )
            )
        pairs.extend(_paired_rows(part, model, pool, frame.day.min()))
    summary, paired = pd.DataFrame(rows), pd.DataFrame(pairs)
    summary.to_csv(Path(out) / "copula_summary.csv", index=False)
    paired.to_csv(Path(out) / "copula_paired.csv", index=False)
    return summary, paired
