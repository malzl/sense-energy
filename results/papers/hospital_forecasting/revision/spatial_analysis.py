"""Compare forecast surprises at training-load neighbours and distance-matched controls.

This is a held-out diagnostic of simultaneous errors. Controls are fixed from the
training-period network and site metadata, without access to any forecast errors.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[3]
sys.path.insert(0, str(REPOSITORY / "code/scripts/hospital_forecast"))
from copula_pairs import mid_pit  # noqa: E402
from design import TZ, load, positions  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import at_lead, path_for  # noqa: E402
from spatial import adjacency, geography  # noqa: E402


def peer_matches(graph, distance, roster):
    """Match directed edges to different control sites without replacement within focal."""
    trust = roster.organisation_name.to_numpy()
    inpatient = roster.inpatient.to_numpy(dtype=bool)
    eligible = ~(graph | graph.T | np.eye(len(graph), dtype=bool))
    rows = []
    for focal, edges in enumerate(graph):
        peers = np.flatnonzero(edges)
        controls = np.flatnonzero(eligible[focal])
        half = np.abs(np.log1p(distance[focal, peers, None]) - np.log1p(distance[focal, controls]))
        same_trust = (trust[focal] == trust[peers, None]) == (trust[focal] == trust[controls])
        possible = (
            same_trust & (inpatient[peers, None] == inpatient[controls]) & (half <= np.log(2))
        )
        cost = np.where(possible, half, 1e5)
        pi, ci = linear_sum_assignment(cost)
        for i, j in zip(pi, ci, strict=True):
            if possible[i, j]:
                rows.append(
                    (
                        focal,
                        peers[i],
                        controls[j],
                        distance[focal, peers[i]],
                        distance[focal, controls[j]],
                    )
                )
    return pd.DataFrame(rows, columns=["focal", "peer", "control", "peer_km", "control_km"])


def error_arrays(out, test, a, panel, lead):
    """Build timestamp-by-site matrices on the archived five-lead intersection."""
    row, slot = np.where(panel.mask)
    ticks, _ = positions(test)
    time = ticks[panel.mask]
    u, ix = np.unique(time, return_inverse=True)
    js = test.j.to_numpy()[row]
    assert len(set(zip(ix, js, strict=True))) == len(ix)
    q = np.load(path_for(out, "chronos2_load", lead), mmap_mode="r")[row, slot]
    measures = []
    for values in [mid_pit(panel.y, q), panel.y > q[:, 11], panel.y < q[:, 1]]:
        result = np.full((len(u), a["y"].shape[1]), np.nan)
        result[ix, js] = values
        measures.append(result)
    target_time = pd.DatetimeIndex(pd.to_datetime(a["utc"][u], unit="ns", utc=True)).tz_convert(TZ)
    by_target = (
        pd.DataFrame(
            {
                "ix": ix,
                "holiday": test.holiday.to_numpy()[row],
                "issue": at_lead(test, a, lead).issue.iloc[row].to_numpy(),
            }
        )
        .drop_duplicates("ix")
        .set_index("ix")
        .reindex(np.arange(len(u)))
    )
    day = target_time.normalize().tz_localize(None)
    dt = (target_time - pd.DatetimeIndex(by_target.issue)).total_seconds() / (30 * 60)
    cells = pd.DataFrame(
        {
            "slot": target_time.hour * 2 + target_time.minute // 30,
            "elapsed": dt.astype(int),
            "day_type": np.select(
                [by_target.holiday, day.dayofweek >= 5], ["holiday", "weekend"], default="weekday"
            ),
            "season": day.month % 12 // 3,
            "block": (day - day.min()).days // 14,
            "day": day,
        }
    )
    return measures, cells


def contributions(measures, index, triple):
    f, p, c = triple
    pit, upper, lower = measures
    arms = [pit[index][:, j] for j in (f, p, c)]
    present = np.logical_and.reduce([np.isfinite(x) for x in arms])
    n = present.sum(axis=0)
    # Replicates the original clock-specific midrank diagnostic on triple-common observations.
    present &= n[None, :] >= 4
    n = present.sum(axis=0)
    z = []
    for arm in arms:
        r = pd.DataFrame(np.where(present, arm, np.nan)).rank().to_numpy()
        z.append(np.nan_to_num((r - (n + 1) / 2) / np.maximum(n, 1)))
    stats = [
        n,
        *(np.square(x).sum(axis=0) for x in z),
        (z[0] * z[1]).sum(axis=0),
        (z[0] * z[2]).sum(axis=0),
    ]
    for indicator in (upper, lower):
        event = [np.where(present, indicator[index][:, v], 0) for v in (f, p, c)]
        focal_events = event[0].sum(axis=0)
        stats.append(focal_events)
        for donor in event[1:]:
            joint = (donor * event[0]).sum(axis=0)
            independent = (donor.sum(axis=0) / np.maximum(n, 1)) * focal_events
            stats.extend((joint, independent))
    return np.stack(stats)


def paired_metrics(sums, matches):
    # Compare peer and control on identical timestamps, then weight focal sites equally.
    n, f2, p2, c2, fp, fc, upn, up_p, up_p0, up_c, up_c0, lon, lo_p, lo_p0, lo_c, lo_c0 = sums
    eligible = (n >= 96) & (f2 > 0) & (p2 > 0) & (c2 > 0) & (upn > 0) & (lon > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = pd.DataFrame(
            {
                "focal": matches.focal,
                "peer": matches.peer,
                "control": matches.control,
                "n": n,
                "peer_rho": fp / np.sqrt(f2 * p2),
                "control_rho": fc / np.sqrt(f2 * c2),
                "peer_upper_pct": 100 * up_p / upn,
                "control_upper_pct": 100 * up_c / upn,
                "peer_upper_excess": 100 * (up_p - up_p0) / upn,
                "control_upper_excess": 100 * (up_c - up_c0) / upn,
                "peer_lower_excess": 100 * (lo_p - lo_p0) / lon,
                "control_lower_excess": 100 * (lo_c - lo_c0) / lon,
            }
        )[eligible]
    return result


def estimate(frame, metric):
    by_focal = frame.groupby("focal")[[f"peer_{metric}", f"control_{metric}"]].mean()
    return np.array(
        [
            by_focal.iloc[:, 0].mean(),
            by_focal.iloc[:, 1].mean(),
            (by_focal.iloc[:, 0] - by_focal.iloc[:, 1]).mean(),
        ]
    )


def peak_summary():
    """Aggregate observed trust-day peak coverage with full-curve joint date resampling."""
    records = []
    methods = ["iid", "empirical_time", "empirical"]
    for study in ["main", "mobility"]:
        folder = REPOSITORY / "results/experiments/hospital_forecast" / study / "horizons"
        daily = pd.read_csv(folder / "trust_days.csv", parse_dates=["day"])
        summary = pd.read_csv(folder / "trust_summary.csv").query("pool == 'trust'")
        paired = pd.read_csv(folder / "trust_paired.csv").query("pool == 'trust'")
        subset = daily.query("pool == 'trust' and model == 'chronos2_load' and method in @methods")
        for lead, part in subset.groupby("lead"):
            grid = part.pivot(index=["group", "day"], columns="method", values="peak_coverage80")[
                methods
            ]
            assert grid.notna().all().all()
            groups = grid.index.get_level_values("group")
            days = grid.index.get_level_values("day")
            group, group_labels = pd.factorize(groups, sort=True)
            block, blocks = pd.factorize((days - daily.day.min()).days // 14, sort=True)
            count = np.zeros((len(blocks), len(group_labels)))
            events = np.zeros((*count.shape, len(methods)))
            np.add.at(count, (block, group), 1)
            np.add.at(events, (block, group), grid.to_numpy())
            draws = np.random.default_rng(413).multinomial(
                len(blocks), np.full(len(blocks), 1 / len(blocks)), size=999
            )
            enough = (draws @ count > 0).all(axis=1)
            draw_n = draws[enough] @ count
            draw_events = (draws[enough] @ events.reshape(len(blocks), -1)).reshape(
                -1, len(group_labels), len(methods)
            )
            boot = 100 * (draw_events / draw_n[:, :, None]).mean(axis=1)
            got = 100 * (events.sum(0) / count.sum(0)[:, None]).mean(0)
            for i, method in enumerate(methods):
                score = summary.query("lead==@lead and method==@method").iloc[0]
                assert np.isclose(got[i], 100 * score.peak_coverage80)
                lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
                record = dict(
                    study=study,
                    lead=lead,
                    method=method,
                    peak_coverage80_pct=got[i],
                    coverage_lo=lo,
                    coverage_hi=hi,
                    peak_width80_kwh=score.peak_width80_kwh,
                    peak_ncrps=score.peak_ncrps,
                    peak_timing_mae_h=score.peak_timing_mae_h,
                    trusts=len(group_labels),
                    dates=days.nunique(),
                    trust_days=len(grid),
                    date_blocks=len(blocks),
                    bootstrap_replicates=enough.sum(),
                )
                if i:
                    reference = methods[i - 1]
                    comparison = paired.query(
                        "lead==@lead and method==@method and reference==@reference"
                    ).set_index("metric")
                    delta = comparison.loc["peak_coverage80"]
                    limits = np.quantile(boot[:, i] - boot[:, i - 1], [0.025, 0.975])
                    assert np.allclose(limits, [100 * delta.lo, 100 * delta.hi])
                    ncrps = comparison.loc["peak_ncrps"]
                    record.update(
                        reference=reference,
                        coverage_change_pp=100 * delta.change,
                        coverage_change_lo=100 * delta.lo,
                        coverage_change_hi=100 * delta.hi,
                        ncrps_change=ncrps.change,
                        ncrps_change_lo=ncrps.lo,
                        ncrps_change_hi=ncrps.hi,
                    )
                records.append(record)
    pd.DataFrame(records).to_csv(HERE / "spatial_peak_summary.csv", index=False)
    score = pd.read_csv(
        REPOSITORY / "results/experiments/hospital_forecast/main/engineering/spatial_paired.csv"
    )
    change = score.query("metric=='site_ncrps' and model=='gp_matched_shrink' and reference=='own'")
    assert sorted(change.lead) == [1, 2, 3, 7, 14]
    change.to_csv(HERE / "spatial_forecast_changes.csv", index=False)


def run():
    out, keys, a = load("main")
    roster = pd.read_csv(out / "roster.csv")
    distance, _ = geography(out)
    matches = peer_matches(
        adjacency(distance, a, "main")["correlation"].astype(bool), distance, roster
    )
    triple = tuple(matches[k].to_numpy() for k in ("focal", "peer", "control"))
    test = keys[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, a)
    assert len(panel.y) == 239703 and panel.dates == 69
    records = []
    for lead in (1, 2, 3, 7, 14):
        values, cells = error_arrays(out, test, a, panel, lead)
        for condition, strata in {
            "clock and elapsed lead": ["slot", "elapsed"],
            "clock, elapsed lead, season and day type": ["slot", "elapsed", "season", "day_type"],
        }.items():
            grouped = cells.groupby(strata, sort=False).indices.values()
            sums = sum(contributions(values, i, triple) for i in grouped)
            by_triple = paired_metrics(sums, matches)
            trusts = roster.organisation_name.to_numpy()
            # A trust deletion removes its sites in each role, including comparison donors.
            deleted_trusts = [
                by_triple.loc[
                    np.logical_and.reduce(
                        [trusts[by_triple[k]] != t for k in ("focal", "peer", "control")]
                    )
                ]
                for t in np.unique(trusts)
            ]
            for metric in ("rho", "upper_pct", "upper_excess", "lower_excess"):
                peer, control, difference = estimate(by_triple, metric)
                deletion = [estimate(d, metric)[2] for d in deleted_trusts]
                records.append(
                    {
                        "lead": lead,
                        "conditioning": condition,
                        "metric": metric,
                        "peer": peer,
                        "control": control,
                        "difference": difference,
                        "leave_one_trust_out_min": min(deletion),
                        "leave_one_trust_out_max": max(deletion),
                        "matched_triples": len(by_triple),
                        "focal_sites": by_triple.focal.nunique(),
                        "focal_trusts": len(set(trusts[by_triple.focal])),
                        "triple_halfhours": by_triple.n.sum(),
                        "min_triple_halfhours": int(by_triple.n.min()),
                        "median_peer_distance_km": matches.loc[by_triple.index, "peer_km"].median(),
                        "median_control_distance_km": matches.loc[
                            by_triple.index, "control_km"
                        ].median(),
                        "median_paired_absolute_distance_gap_km": (
                            matches.loc[by_triple.index, "control_km"]
                            - matches.loc[by_triple.index, "peer_km"]
                        )
                        .abs()
                        .median(),
                    }
                )
    pd.DataFrame(records).to_csv(HERE / "spatial_summary.csv", index=False)


if __name__ == "__main__":
    peak_summary()
    run()
