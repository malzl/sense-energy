"""Chronos trust scenarios and coincident site forecast misses as warning time increases."""

import sys
import zlib

import numpy as np
import pandas as pd
from copula import MEMBERS, Copulas, error_ranks, grids, groups, pack
from copula_dates import historical_issues
from copula_pairs import diagnose, mid_pit, observations, relation_groups
from copula_pairs import summarize as summarize_pairs
from copula_scores import score_day
from copula_summary import summarize as summarize_scenarios
from design import DATES, load, positions
from horizon_design import LEADS, TZ, at_lead, path_for


def eligibility(k, a):
    return np.logical_and.reduce([at_lead(k, a, lead).eligible.to_numpy() for lead in LEADS])


def run(study):
    out, k, a = load(study)
    destination = out / "horizons"
    destination.mkdir(exist_ok=True)
    test = k[k.split.eq("test")]
    hist = historical_issues(k)
    deadline = at_lead(test, a, max(LEADS)).issue.min()
    closed = (hist.day + pd.Timedelta(days=1)).dt.tz_localize(TZ) <= deadline
    usable_hist = closed.to_numpy() & eligibility(hist, a)
    common = eligibility(test, a)
    usable = common & test.scheduled.to_numpy()
    keys = test.loc[usable]
    t, valid = positions(keys)
    original = a["y"][t, keys.j.to_numpy()[:, None]]
    valid &= np.isfinite(original)
    row, slot = np.where(valid)
    frame = keys.iloc[row][["site", "day", "holiday"]].reset_index(drop=True)
    frame["target"] = pd.to_datetime(a["utc"][t[valid]], unit="ns", utc=True)
    _, _, sites, pair_ids, i, j = observations(study)
    relation = relation_groups(pair_ids)
    roster = pd.read_csv(out / "roster.csv")
    calendar = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    fit = (calendar >= DATES[study][0]) & (calendar <= DATES[study][1])
    scale = np.nanmean(a["y"][fit], axis=0, dtype=np.float64)
    summaries = []
    comparisons = []
    supports = []
    raw = []
    associations = []
    for lead in LEADS:
        history_grid = np.load(path_for(out, "chronos2_load", lead, history=True), mmap_mode="r")
        prediction = np.load(path_for(out, "chronos2_load", lead), mmap_mode="r")
        hd, yh, qh = pack(hist.loc[usable_hist], history_grid[usable_hist], a)
        days, y, q = pack(keys, prediction[usable], a)
        z = error_ranks(yh, qh, scale)
        native = prediction[usable][row, slot]
        frame["pit"] = mid_pit(original[valid], native)
        frame["upper"] = (original[valid] > native[:, 11]).astype(float)
        frame["lower"] = (original[valid] < native[:, 1]).astype(float)
        earlier = at_lead(keys, a, lead).issue.iloc[row].reset_index(drop=True)
        frame["lead"] = ((frame.target - earlier) / pd.Timedelta(minutes=30)).astype(int)
        for condition in ["clock", "clock, season and day type"]:
            result, blocks, loo = diagnose(frame, sites, pair_ids, i, j, condition, False)
            associations.append(
                summarize_pairs(result, relation, blocks, loo).assign(
                    lead=lead, condition=condition
                )
            )
        records = []
        for pool, name, js in groups(roster, yh):
            cal = z[:, :, js]
            nc = int(np.isfinite(cal).all(axis=(1, 2)).sum())
            scored = np.flatnonzero(np.isfinite(y[:, :, js]).all(axis=(1, 2)))
            supports.append(
                dict(
                    lead=lead,
                    pool=pool,
                    group=name,
                    sites=len(js),
                    calibration_days=nc,
                    test_days=len(scored),
                    last_calibration_target=hd.max(),
                    earliest_test_issue=deadline.isoformat(),
                )
            )
            if nc < 8:
                continue
            coupling = Copulas(cal)
            for d in scored:
                date = pd.Timestamp(days[d])
                rng = np.random.default_rng([413, zlib.crc32(name.encode()), date.toordinal()])
                g = grids(q[d][:, js], MEMBERS)
                for method, ranks in coupling.ranks(rng, MEMBERS):
                    scenario = np.take_along_axis(g, ranks, axis=0)
                    records.append(
                        dict(
                            model="chronos2_load",
                            pool=pool,
                            group=name,
                            sites=len(js),
                            day=date,
                            method=method,
                            **score_day(scenario, y[d][:, js], scale[js]),
                        )
                    )
        daily = pd.DataFrame(records)
        folder = destination / f"d{lead:02d}"
        folder.mkdir(exist_ok=True)
        s, c = summarize_scenarios(folder, daily)
        summaries.append(s.assign(lead=lead))
        comparisons.append(c.assign(lead=lead))
        raw.append(daily.assign(lead=lead))
        print(study, lead, len(daily), flush=True)
    for name, pieces in [
        ("trust_summary", summaries),
        ("trust_paired", comparisons),
        ("trust_days", raw),
        ("pair_dependence", associations),
    ]:
        pd.concat(pieces, ignore_index=True).to_csv(destination / (name + ".csv"), index=False)
    pd.DataFrame(supports).to_csv(destination / "trust_support.csv", index=False)


if __name__ == "__main__":
    for study in sys.argv[1:] or DATES:
        run(study)
