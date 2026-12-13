"""Simultaneous Chronos-2 forecast residual ranks and paired decile misses.

Each paired clock cell uses exactly the dates observed at both hospitals. The
conditional independence reference preserves each hospital's empirical miss
frequency within that cell. Pair order is symmetrised when conditioning on a miss.
Only regular forecast dates enter this diagnostic. The first 12 describe calibration;
a subsequent origin must follow the end of the last calibration target day.
"""

import argparse

import numpy as np
import pandas as pd
from design import DATES, TZ, load, positions
from spatial import LEVELS, adjacency, geography

MIN_CELL = 4
MIN_OVERLAP = 96
STRATA = {
    "clock": ["slot", "lead"],
    "clock and day type": ["slot", "lead", "day_type"],
    "clock and season": ["slot", "lead", "season"],
    "clock, season and day type": ["slot", "lead", "season", "day_type"],
}


def mid_pit(y, quantiles):
    """Mid-CDF under linear interpolation of native quantiles and constant end tails."""
    if not np.isfinite(quantiles).all() or np.any(np.diff(quantiles, axis=1) < 0):
        raise ValueError("Invalid native quantiles")
    left = (quantiles < y[:, None]).sum(axis=1)
    right = (quantiles <= y[:, None]).sum(axis=1)
    rows = np.arange(len(y))
    lo = np.clip(left - 1, 0, len(LEVELS) - 1)
    hi = np.clip(left, 0, len(LEVELS) - 1)
    q_lo, q_hi = quantiles[rows, lo], quantiles[rows, hi]
    fraction = np.divide(y - q_lo, q_hi - q_lo, out=np.zeros(len(y)), where=q_hi > q_lo)
    pit = LEVELS[lo] + fraction * (LEVELS[hi] - LEVELS[lo])
    pit[left == 0] = 0
    pit[left == len(LEVELS)] = 1
    equal = left < right
    lower_level = np.where(left == 0, 0.0, LEVELS[np.minimum(left, len(LEVELS) - 1)])
    upper_level = np.where(right == len(LEVELS), 1.0, LEVELS[np.maximum(right - 1, 0)])
    pit[equal] = (lower_level[equal] + upper_level[equal]) / 2
    return pit


def observations(study):
    out, keys, arrays = load(study)
    test = keys[keys.split.eq("test")].reset_index(drop=True)
    t, valid = positions(test)
    raw = arrays["y"][t, test.j.to_numpy()[:, None]]
    valid &= np.isfinite(raw) & test.scheduled.to_numpy()[:, None]
    row, slot = np.where(valid)
    frame = test.iloc[row][["site", "issue", "day", "holiday"]].reset_index(drop=True)
    y = raw[valid]
    frame["target"] = pd.to_datetime(arrays["utc"][t[valid]], unit="ns", utc=True)
    frame["lead"] = ((frame.target - frame.issue) / pd.Timedelta(minutes=30)).astype(int)
    q = np.load(out / "distributions/chronos2_load.npy", mmap_mode="r")[row, slot]
    frame["pit"] = mid_pit(y, q)
    frame["upper"] = (y > q[:, np.flatnonzero(np.isclose(LEVELS, 0.9)).item()]).astype(float)
    frame["lower"] = (y < q[:, np.flatnonzero(np.isclose(LEVELS, 0.1)).item()]).astype(float)
    if frame.duplicated(["target", "site"]).any():
        raise ValueError("More than one forecast per hospital and target half-hour")
    cutoff = sorted(frame.day.unique())[11] + pd.Timedelta(days=1)
    frame["split"] = np.where(frame.day < cutoff, "calibration", "heldout")
    frame = frame[frame.day.lt(cutoff) | (frame.issue >= pd.Timestamp(cutoff).tz_localize(TZ))]
    if (
        frame.loc[frame.split.eq("calibration"), "target"].max() + pd.Timedelta(minutes=30)
        > frame.loc[frame.split.eq("heldout"), "issue"].min()
    ):
        raise ValueError("Calibration targets overlap held-out issues")

    dist, _ = geography(out)
    roster = pd.read_csv(out / "roster.csv").set_index("site")
    peers = adjacency(dist, arrays, study)["correlation"].astype(bool)
    i, j = np.triu_indices(len(roster), k=1)
    pairs = pd.DataFrame(
        {
            "site_a": roster.index[i],
            "site_b": roster.index[j],
            "distance_km": dist[i, j],
            "same_trust": roster.organisation_name.to_numpy()[i]
            == roster.organisation_name.to_numpy()[j],
            "load_neighbour": peers[i, j] | peers[j, i],
        }
    )
    return out, frame, roster.index, pairs, i, j


def tail_counts(valid, event, i, j):
    """Per-pair one- and two-hospital counts on simultaneous observations."""
    valid = valid.astype(float)
    event = np.where(valid, event, 0.0)
    marg = event.T @ valid
    return np.stack([(valid.T @ valid)[i, j], marg[i, j], marg[j, i], (event.T @ event)[i, j]])


def per_cell(counts):
    n, a, b, joint = counts
    expected = a * b / np.maximum(n, 1)
    return np.where(n >= MIN_CELL, np.stack([n, a + b, joint, expected]), 0.0)


def ranks(x, valid, i, j):
    common = valid[:, i] & valid[:, j]
    count = common.sum(axis=0)
    eligible = count >= MIN_CELL
    x_a = pd.DataFrame(np.where(common, x[:, i], np.nan)).rank().to_numpy()
    x_b = pd.DataFrame(np.where(common, x[:, j], np.nan)).rank().to_numpy()
    scale = np.maximum(1, count)
    a = np.nan_to_num((x_a - (count + 1) / 2) / scale)
    b = np.nan_to_num((x_b - (count + 1) / 2) / scale)
    return np.stack([(a * a).sum(0), (b * b).sum(0), (a * b).sum(0)]) * eligible


def safe_ratio(a, b):
    return np.divide(
        a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b > 0
    )


def diagnose(frame, sites, pairs, i, j, condition, leave_blocks):
    pivot = frame.pivot(index="target", columns="site", values=["pit", "upper", "lower"])
    pit, upper, lower = [
        pivot[c].reindex(columns=sites).to_numpy() for c in ["pit", "upper", "lower"]
    ]
    calendar = frame.drop_duplicates("target").set_index("target").loc[pivot.index]
    local = calendar.index.tz_convert(TZ)
    calendar["slot"] = local.hour * 2 + local.minute // 30
    calendar["day_type"] = np.select(
        [calendar.holiday, calendar.day.dt.dayofweek >= 5],
        ["holiday", "weekend"],
        default="weekday",
    )
    calendar["season"] = calendar.day.dt.month.mod(12).floordiv(3)
    group = STRATA[condition]
    if calendar.reset_index().duplicated(["day", *group]).any():
        raise ValueError("Clock cells repeat within a forecast day")
    blocks = ((calendar.day - calendar.day.min()).dt.days // 14).to_numpy()
    block_ids = np.unique(blocks) if leave_blocks else np.array([], dtype=int)
    sumsq = np.zeros((3, len(i)))
    tails = np.zeros((2, 4, len(i)))
    loo_tails = np.zeros((len(block_ids), *tails.shape))
    for ix in calendar.groupby(group, sort=False).indices.values():
        sub = pit[ix]
        valid = np.isfinite(sub)
        sumsq += ranks(sub, valid, i, j)
        for t, events in enumerate([lower, upper]):
            counts = tail_counts(valid, events[ix], i, j)
            contribution = per_cell(counts)
            tails[t] += contribution
            for b, block in enumerate(block_ids):
                member = blocks[ix] == block
                if np.any(member):
                    removed = tail_counts(valid[member], events[ix][member], i, j)
                    loo_tails[b, t] += per_cell(counts - removed)
                else:
                    loo_tails[b, t] += contribution
    result = pairs.copy()
    result["clock_rank_correlation"] = safe_ratio(sumsq[2], np.sqrt(sumsq[0] * sumsq[1]))
    result["observations"] = tails[0, 0].astype(int)
    for t, name in enumerate(["lower", "upper"]):
        _, margins, joint, expect = tails[t]
        result[f"{name}_joint"] = joint.astype(int)
        result[f"{name}_independent_joint"] = expect
        result[f"{name}_marginal_events"] = margins.astype(int)
        result[f"{name}_conditional_pct"] = 200 * safe_ratio(joint, margins)
        result[f"{name}_independent_pct"] = 200 * safe_ratio(expect, margins)
    return result, block_ids, loo_tails


def relation_groups(pairs):
    same = pairs.same_trust
    near = pairs.distance_km < 25
    return {
        "all pairs": np.ones(len(pairs), dtype=bool),
        "same trust": same,
        "different trusts": ~same,
        "under 25 km": near,
        "25 to under 100 km": pairs.distance_km.between(25, 100, inclusive="left"),
        "100 km or more": pairs.distance_km >= 100,
        "same trust, under 25 km": same & near,
        "different trusts, under 25 km": ~same & near,
        "same trust, 25 km or more": same & ~near,
        "different trusts, 25 km or more": ~same & ~near,
        "top-four training load neighbour": pairs.load_neighbour,
        "other training load pairs": ~pairs.load_neighbour,
    }


def summarize(frame, groups, blocks, loo_tails):
    rows = []
    for group, selector in groups.items():
        subset = frame[selector & (frame.observations >= MIN_OVERLAP)]
        if len(subset) == 0:
            continue
        row = dict(
            group=group,
            pairs=len(subset),
            sites=len(np.unique(subset[["site_a", "site_b"]].to_numpy().ravel())),
            pair_halfhours=int(subset.observations.sum()),
            median_clock_rank_rho=subset.clock_rank_correlation.median(),
            p10_clock_rank_rho=subset.clock_rank_correlation.quantile(0.1),
            p90_clock_rank_rho=subset.clock_rank_correlation.quantile(0.9),
        )
        for t, name in enumerate(["lower", "upper"]):
            observed = subset[f"{name}_joint"].sum()
            expected = subset[f"{name}_independent_joint"].sum()
            denom = subset[f"{name}_marginal_events"].sum()
            row[f"{name}_conditional_pct"] = 200 * safe_ratio(observed, denom)
            row[f"{name}_independent_pct"] = 200 * safe_ratio(expected, denom)
            row[f"{name}_excess_pp"] = 200 * safe_ratio(observed - expected, denom)
            row[f"{name}_lift"] = safe_ratio(observed, expected)
            if len(blocks):
                leave = loo_tails[:, t, :, :][:, :, subset.index]
                keep = leave[:, 0] >= MIN_OVERLAP
                totals = np.where(keep[:, None], leave, 0).sum(axis=2)
                excess = 200 * safe_ratio(totals[:, 2] - totals[:, 3], totals[:, 1])
                row[f"{name}_leave_block_min_pp"] = np.nanmin(excess)
                row[f"{name}_leave_block_max_pp"] = np.nanmax(excess)
        rows.append(row)
    return pd.DataFrame(rows)


def run(study):
    out, frame, sites, pairs, i, j = observations(study)
    records, summaries, stability = [], [], []
    for condition in STRATA:
        by_split = {}
        groups = relation_groups(pairs)
        for split in ["calibration", "heldout"]:
            sub = frame[frame.split == split]
            result, blocks, leave = diagnose(sub, sites, pairs, i, j, condition, split == "heldout")
            by_split[split] = result
            if split == "calibration":
                supported = result.clock_rank_correlation.where(result.observations >= MIN_OVERLAP)
                q10, q90 = supported.quantile([0.1, 0.9])
                groups["top decile of calibration rank correlation"] = supported >= q90
                groups["bottom decile of calibration rank correlation"] = supported <= q10
            records.append(result.assign(study=study, split=split, condition=condition))
            summaries.append(
                summarize(result, groups, blocks, leave).assign(
                    study=study,
                    split=split,
                    condition=condition,
                    dates=sub.day.nunique(),
                    start=sub.day.min(),
                    end=sub.day.max(),
                    leave_out_14day_blocks=len(blocks),
                )
            )
        cal = by_split["calibration"]
        test = by_split["heldout"]
        for name, selector in groups.items():
            support = (
                selector
                & (cal.observations >= MIN_OVERLAP)
                & (test.observations >= MIN_OVERLAP)
                & cal.clock_rank_correlation.notna()
                & test.clock_rank_correlation.notna()
            )
            if support.sum() < 4:
                continue
            c = cal.clock_rank_correlation[support]
            e = test.clock_rank_correlation[support]
            stability.append(
                dict(
                    study=study,
                    condition=condition,
                    group=name,
                    pairs=int(support.sum()),
                    calibration_median_rho=c.median(),
                    heldout_median_rho=e.median(),
                    pair_order_spearman=c.corr(e, method="spearman"),
                )
            )
    pd.concat(records).to_csv(out / "copula_pairs.csv", index=False)
    summary = pd.concat(summaries)
    summary.to_csv(out / "copula_pairs_summary.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "copula_pairs_stability.csv", index=False)
    print(
        summary.loc[
            (summary.split == "heldout")
            & (summary.condition == "clock")
            & summary.group.isin(
                ["all pairs", "same trust", "different trusts", "top-four training load neighbour"]
            ),
            [
                "study",
                "group",
                "dates",
                "pairs",
                "median_clock_rank_rho",
                "lower_conditional_pct",
                "lower_independent_pct",
                "upper_conditional_pct",
                "upper_independent_pct",
            ],
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", default=list(DATES))
    for selected in parser.parse_args().studies:
        run(selected)
