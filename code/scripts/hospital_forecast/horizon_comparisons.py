"""Paired calendar-block uncertainty for trust leads and site planning scenarios."""

import sys

import numpy as np
import pandas as pd
from copula_summary import METRICS
from design import DATES
from windows import OUT

REPLICATES = 3999


def paired(left, right, metrics, truth):
    """Create one equally observed difference per group and UK local target date."""
    keys = ["group", "day"]
    a = left.set_index(keys, verify_integrity=True).sort_index()
    b = right.set_index(keys, verify_integrity=True).sort_index()
    ix = a.index.intersection(b.index)
    if not len(ix):
        raise ValueError("No matching date and group")
    if not np.allclose(a.loc[ix, truth], b.loc[ix, truth], rtol=0, atol=1e-8):
        raise ValueError("Matched rows do not share observations or site scales")
    return a.loc[ix, metrics] - b.loc[ix, metrics]


def disjoint(frame, h):
    dates = frame.index.get_level_values("day")
    selected = []
    for day in dates.unique().sort_values():
        if not selected or (day - selected[-1]).days >= h:
            selected.append(day)
    return frame.loc[dates.isin(selected)]


def intervals(diff, anchor, length, equal_group, scheme):
    dates = diff.index.get_level_values("day")
    original_labels = diff.index.get_level_values("group")
    groups, names = pd.factorize(original_labels, sort=True)
    block, block_names = pd.factorize((dates - anchor).days // length, sort=True)
    ng, nb = len(names), len(block_names)
    counts = np.zeros((nb, ng), dtype=float)
    np.add.at(counts, (block, groups), 1)
    sums = np.zeros((nb, ng, len(diff.columns)))
    np.add.at(sums, (block, groups), diff.to_numpy(float))
    if not np.isfinite(sums).all():
        raise ValueError("Non-finite score difference on matched support")
    if equal_group:
        point = (sums.sum(axis=0) / counts.sum(axis=0)[:, None]).mean(axis=0)
    else:
        point = sums.sum(axis=(0, 1)) / counts.sum()
    draws = np.empty((0, len(diff.columns)))
    if nb >= 4:
        # A draw repeats a complete block for every UK site/trust jointly.
        w = np.random.default_rng(413).multinomial(nb, np.full(nb, 1 / nb), size=REPLICATES)
        if equal_group:
            n = w @ counts
            present = (n > 0).all(axis=1)
            sampled = (w[present] @ sums.reshape(nb, -1)).reshape(-1, ng, len(diff.columns))
            draws = (sampled / n[present, :, None]).mean(axis=1)
        else:
            draws = (w @ sums.sum(axis=1)) / (w @ counts.sum(axis=1))[:, None]
    bounds = np.full((2, len(diff.columns)), np.nan)
    if len(draws) >= 2:
        bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    result = []
    for i, metric in enumerate(diff.columns):
        factor = 100 if "coverage" in metric else 1
        if "coverage" in metric or "ncrps" in metric:
            unit = "percentage points"
        elif metric.endswith("_kwh"):
            unit = "kWh"
        elif metric.endswith("_h"):
            unit = "hours"
        else:
            unit = "standardized score"
        result.append(
            dict(
                scheme=scheme,
                metric=metric,
                unit=unit,
                change=factor * point[i],
                lo=factor * bounds[0, i],
                hi=factor * bounds[1, i],
                groups=ng,
                group_days=len(diff),
                dates=dates.nunique(),
                block_days=length,
                block_anchor=anchor.date(),
                blocks=nb,
                min_blocks_per_group=int((counts > 0).sum(axis=0).min()),
                bootstrap_draws=len(draws),
            )
        )
    return pd.DataFrame(result)


def run(study):
    folder = OUT / study / "horizons"
    anchor = pd.Timestamp(DATES[study][4])
    trusts = pd.read_csv(folder / "trust_days.csv", parse_dates=["day"]).query("pool == 'trust'")
    trust_results = []
    truth = ["aggregate_mean_kwh", "peak_actual_kwh", "site_scale_sum_kwh", "sites"]
    for (model, method), arm in trusts.groupby(["model", "method"]):
        for h, earlier in arm.loc[arm.lead.ne(1)].groupby("lead"):
            diff = paired(earlier, arm[arm.lead.eq(1)], list(METRICS), truth)
            for length in (14, 28):
                result = intervals(diff, anchor, length, True, f"all_dates_{length}d")
                trust_results.append(
                    result.assign(
                        study=study,
                        model=model,
                        method=method,
                        lead=h,
                        reference_lead=1,
                        weighting="equal_trust",
                    )
                )
    plans = pd.read_csv(folder / "planning_days.csv", parse_dates=["end_day"])
    plans = plans.rename(columns={"end_day": "day", "site": "group"})
    planning_results = []
    metrics = ["crps_kwh", "ncrps_pct", "coverage80", "width80_kwh"]
    for (h, quantity), arm in plans.groupby(["days_ahead", "quantity"]):
        empirical = arm[arm.method.eq("empirical_paths")]
        independent = arm[arm.method.eq("independent_halfhours")]
        diff = paired(empirical, independent, metrics, ["actual_kwh"])
        if len(diff) != len(empirical) or len(diff) != len(independent):
            raise ValueError("A method is absent at a scored site-window")
        for sample, length, scheme in [
            (diff, 28, "all_dates_28d"),
            (disjoint(diff, h), 14, "disjoint_end_dates_14d"),
        ]:
            result = intervals(sample, anchor, length, False, scheme)
            planning_results.append(
                result.assign(
                    study=study,
                    model="chronos2_load",
                    method="empirical_paths",
                    reference="independent_halfhours",
                    days_ahead=h,
                    quantity=quantity,
                    weighting="site_window",
                )
            )
    for name, result in [
        ("trust_lead_changes", trust_results),
        ("planning_paired", planning_results),
    ]:
        target = folder / (name + ".csv")
        tmp = target.with_suffix(".tmp")
        pd.concat(result, ignore_index=True).to_csv(tmp, index=False)
        tmp.replace(target)


if __name__ == "__main__":
    for cohort in sys.argv[1:] or DATES:
        run(cohort)
