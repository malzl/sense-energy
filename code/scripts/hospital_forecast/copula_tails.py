"""Verify joint decile-miss probabilities on the fixed-roster copula experiment.

Event definitions use each frozen model's native site-specific q10 and q90. A
half-hour is positive when at least two sites are strictly in the specified tail.
The analytical independence check uses exactly the sitewise discrete 64-member
margins, stripping simulation error from its probability without changing the event.
"""

import argparse

import numpy as np
import pandas as pd
from copula import MEMBERS, MODELS, evaluate
from copula_summary import KEYS, METHODS, _paired_rows
from design import DATES
from spatial import LEVELS

TAILS = ["upper", "lower"]
BINS = np.array([0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
KEY = [*KEYS, "sites", "method"]


def independent_two_or_more(p):
    """Poisson-binomial tail for independent Bernoulli events in each row."""
    none = np.ones(len(p))
    one = np.zeros(len(p))
    for prob in p.T:
        one = one * (1 - prob) + none * prob
        none = none * (1 - prob)
    return np.clip(1 - none - one, 0, 1)


def tail_day(scenario, actual, scales, quantiles):
    if actual.shape[1] < 2:
        raise ValueError("This event requires at least two hospitals")
    result = {}
    for tail, alpha, compare in [("upper", 0.9, np.greater), ("lower", 0.1, np.less)]:
        boundary = quantiles[:, :, np.flatnonzero(np.isclose(LEVELS, alpha)).item()]
        members = compare(scenario, boundary)
        occurred = compare(actual, boundary).sum(axis=-1) >= 2
        probabilities = (members.sum(axis=-1) >= 2).mean(axis=0)
        result[tail + "_observed"] = occurred
        result[tail + "_probability"] = probabilities.astype(np.float32)
        result[tail + "_independent"] = independent_two_or_more(members.mean(axis=0))
    return result


def event_table(days):
    time = len(days.upper_probability.iloc[0])
    cols = days[KEY].iloc[np.arange(len(days)).repeat(time)].reset_index(drop=True)
    cols["local_halfhour"] = np.tile(np.arange(time, dtype=np.int16), len(days))
    for key in [
        tail + suffix for tail in TAILS for suffix in ["_observed", "_probability", "_independent"]
    ]:
        cols[key] = np.stack(days[key]).ravel()
    return cols


def summarize(out, cases):
    # Days have a common 48-half-hour horizon and cells carry the same support for all methods.
    for t in TAILS:
        cases[t + "_brier"] = (
            cases[t + "_probability"].astype(float) - cases[t + "_observed"]
        ) ** 2
        cases[t + "_exact_brier"] = (cases[t + "_independent"] - cases[t + "_observed"]) ** 2
    metrics = [
        t + suffix
        for t in TAILS
        for suffix in ["_observed", "_probability", "_independent", "_brier", "_exact_brier"]
    ]
    days = cases.groupby(KEY, observed=True)[metrics].mean().reset_index()
    sizes = days.groupby(KEYS, observed=True).size()
    if not (sizes == len(METHODS)).all():
        raise ValueError("Unmatched method support")
    same = days.groupby(KEYS, observed=True)[
        [t + s for t in TAILS for s in ["_observed", "_independent", "_exact_brier"]]
    ].nunique()
    if not (same == 1).all().all():
        raise ValueError("Marginal event definitions or discrete margins changed across copulas")
    base = pd.read_csv(out / "copula_days.csv", usecols=KEY, parse_dates=["day"])
    pd.testing.assert_frame_equal(
        base[KEY].sort_values(KEY).reset_index(drop=True),
        days[KEY].sort_values(KEY).reset_index(drop=True),
        check_dtype=False,
    )
    cases[
        KEY
        + ["local_halfhour"]
        + [t + s for t in TAILS for s in ["_observed", "_probability", "_independent"]]
    ].to_parquet(out / "copula_tail_probabilities.parquet", index=False)
    days.to_csv(out / "copula_tail_days.csv", index=False)
    by_group = (
        days.groupby(["pool", "group", "model", "method", "sites"], observed=True)[metrics]
        .mean()
        .reset_index()
    )
    by_group.to_csv(out / "copula_tail_groups.csv", index=False)
    estimates = (
        by_group.groupby(["pool", "model", "method"], observed=True)[metrics].mean().reset_index()
    )
    estimates = estimates.merge(
        days.groupby(["pool", "model", "method"], observed=True)
        .agg(groups=("group", "nunique"), dates=("day", "nunique"), group_days=("day", "size"))
        .reset_index(),
        on=["pool", "model", "method"],
        validate="one_to_one",
    )
    estimates.to_csv(out / "copula_tail_summary.csv", index=False)
    pairs = []
    for (pool, model), part in days.groupby(["pool", "model"], observed=True):
        endpoints = [t + "_brier" for t in TAILS]
        pairs.extend(_paired_rows(part, model, pool, days.day.min(), metrics=endpoints))
        # Is apparent improvement merely due to using a finite sample for the independent arm?
        exact = part.copy()
        iid = exact.method.eq("iid")
        for t in TAILS:
            exact.loc[iid, t + "_brier"] = exact.loc[iid, t + "_exact_brier"].to_numpy()
        comparisons = _paired_rows(exact, model, pool, days.day.min(), metrics=endpoints)
        pairs.extend(
            dict(row, reference="exact_independence")
            for row in comparisons
            if row["reference"] == "iid"
        )
    pd.DataFrame(pairs).to_csv(out / "copula_tail_paired.csv", index=False)

    # Every group's total case weight is one. Conditioning those weights on a
    # reliability bin gives calibration consistent with the equal-trust score.
    cases["case_weight"] = 1 / cases.groupby(
        ["pool", "model", "method", "group"], observed=True
    ).day.transform("size")
    bins = []
    for t in TAILS:
        prob = cases[t + "_probability"]
        observed = cases[t + "_observed"]
        assigned = cases[["pool", "model", "method", "group", "day", "case_weight"]].assign(
            bin=np.searchsorted(BINS, prob, side="left"),
            weighted_probability=prob * cases.case_weight,
            weighted_events=observed * cases.case_weight,
            positive_events=observed,
        )
        cols = ["pool", "model", "method", "bin"]
        ctl = (
            assigned.groupby(cols, observed=True)
            .agg(
                groups=("group", "nunique"),
                dates=("day", "nunique"),
                halfhours=("day", "size"),
                actual_events=("positive_events", "sum"),
                weight=("case_weight", "sum"),
                forecast=("weighted_probability", "sum"),
                observed=("weighted_events", "sum"),
            )
            .reset_index()
        )
        ctl["mean_probability"] = ctl.forecast / ctl.weight
        ctl["observed_frequency"] = ctl.observed / ctl.weight
        ctl["equal_group_case_fraction"] = ctl.weight / ctl.groupby(
            cols[:-1], observed=True
        ).weight.transform("sum")
        ctl["bin_lower"] = np.r_[0, BINS[:-1]][ctl.bin]
        ctl["bin_upper"] = BINS[ctl.bin]
        ctl["tail"] = t
        bins.append(ctl.drop(columns=["forecast", "observed", "weight"]))
    reliability = pd.concat(bins, ignore_index=True)
    reliability.to_csv(out / "copula_tail_reliability.csv", index=False)
    return estimates


def run(study):
    out, days, _ = evaluate(study, MODELS, MEMBERS, score_fn=tail_day)
    result = summarize(out, event_table(days))
    print(
        study,
        result.loc[
            result.model.eq("chronos2_load"),
            [
                "pool",
                "method",
                "groups",
                "group_days",
                "upper_probability",
                "upper_observed",
                "upper_brier",
                "lower_brier",
            ],
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", default=list(DATES))
    for selected in parser.parse_args().studies:
        run(selected)
