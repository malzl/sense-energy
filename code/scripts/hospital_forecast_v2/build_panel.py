"""Build the v2 panel: one wall-clock grid of original site import, model inputs and issue cases.

    nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/build_panel.py

Writes results/experiments/hospital_forecast_v2/{panel.npz, roster.csv, ledger.json,
cases/dXX.parquet}. Every rule below uses readings before the test period or before each issue:

* members: meters at roster sites with at least 10% pre-test coverage (else any observed meter);
  one of any pair of meters at a site whose overlapping pre-test readings agree to 99% is dropped;
* outliers: the cleaning rule (robust z > 10, > 5x median, > 3x p99.5) with each meter's
  thresholds taken from pre-test readings only;
* an original site reading needs a non-missing, non-estimated, non-interpolated, non-outlier
  reading at every member meter; exact zeros are missing (the zero-retained variant ``y0``
  reinstates type-1 zero readings);
* model input ``hist`` fills gaps causally: two slots forward, then the original reading a week
  earlier, then forward, then zero before the first reading;
* a case (site, target day, lead) is eligible when at least 269 of the 336 slots before the issue
  and at least one of the last 48 are original. A target slot is scored when it is original and
  its day is not a clock-change day.
"""

import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from common import (
    ACUTE,
    CLOCK_CHANGES,
    DATA,
    DAYS,
    INPATIENT,
    ISSUE_SLOT,
    LEADS,
    NONCLINICAL,
    OUT,
    PRETEST_END,
    bank_holidays,
    true_utc,
)

EXTERNAL = (
    DATA
    / "external/energy_systems_catapult.nhs_energy_consumption.nhs_trust_consumption_data.parquet"
)


def pretest_outliers(values, pretest):
    """Flag implausibly high readings with thresholds from each meter's pre-test readings."""
    flags = np.zeros(values.shape, bool)
    for c in range(values.shape[1]):
        ref = values[pretest, c]
        ref = ref[np.isfinite(ref)]
        if not len(ref):
            continue
        median = np.median(ref)
        if median <= 0:
            continue
        mad = max(np.median(np.abs(ref - median)), 0.05 * median, 0.1)
        p995 = np.quantile(ref, 0.995)
        v = values[:, c]
        with np.errstate(invalid="ignore"):
            flags[:, c] = (0.6745 * (v - median) / mad > 10) & (v > 5 * median) & (v > 3 * p995)
    return flags


def causal_fill(y):
    frame = pd.DataFrame(y)
    return frame.ffill(limit=2).fillna(frame.shift(336)).ffill().fillna(0).to_numpy("float32")


def main(*, return_clean_meters=False):
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = {}
    sites_meta = pd.read_parquet(DATA / "interim/sites.parquet").set_index("site_code")
    index = pd.read_parquet(DATA / "processed/elec/meter/series_index.parquet")
    wide = pd.read_parquet(DATA / "processed/elec/meter/wide_raw.parquet")
    grid = wide.index  # regular 30-minute stamps; the UTC label is the local wall clock
    wall = grid.tz_localize(None)
    day = wall.normalize()
    slot = (wall.hour * 2 + wall.minute // 30).to_numpy()
    assert (pd.Series(slot).groupby(day).size() == 48).all()
    pretest = np.asarray(day <= pd.Timestamp(PRETEST_END))

    clinical = sites_meta.site_use_type.notna() & ~sites_meta.site_use_type.isin(NONCLINICAL)
    index = index[index.site_code.isin(clinical.index[clinical])]
    cover = wide.loc[pretest, index.series_id].notna().mean().to_numpy()
    active = pd.Series(cover >= 0.10, index=index.index)
    active |= ~active.groupby(index.site_code).transform("any") & index.n_observed.gt(0)
    members = index[active].copy()
    old_active = index.coverage_in_grid.ge(0.10)
    old_active |= ~old_active.groupby(index.site_code).transform("any") & index.n_observed.gt(0)
    ledger["active_meters_pretest_rule"] = int(active.sum())
    ledger["active_meters_full_grid_rule"] = int(old_active.sum())
    ledger["active_membership_changed"] = sorted(
        index.series_id[active != old_active].str[-4:].tolist()
    )

    # Identical meters at one site: keep the first identifier in sort order.
    dropped, drop_ids = [], set()
    for site, g in members.groupby("site_code"):
        ids = sorted(g.series_id)
        for i, a_id in enumerate(ids):
            for b_id in ids[i + 1 :]:
                a_v, b_v = wide.loc[pretest, a_id], wide.loc[pretest, b_id]
                both = a_v.notna() & b_v.notna()
                if both.sum() >= 1000 and (a_v[both] == b_v[both]).mean() >= 0.99:
                    drop_ids.add(b_id)
                    dropped.append(
                        {
                            "site": site,
                            "kept": a_id[-4:],
                            "dropped": b_id[-4:],
                            "identical_readings": int((a_v[both] == b_v[both]).sum()),
                        }
                    )
    members = members[~members.series_id.isin(drop_ids)]
    ledger["duplicate_meters_dropped"] = dropped

    # Readings and quality flags at member meters.
    ids = members.series_id.tolist()
    src = ds.dataset(DATA / "interim/consumption_halfhourly.parquet")
    t = src.to_table(
        columns=["mpxn", "datetime", "consumption_kwh", "is_estimated", "is_interpolated"],
        filter=ds.field("mpxn").isin(ids) & (ds.field("energy_type") == "elec"),
    ).to_pandas()
    rows = grid.get_indexer(t.datetime)
    cols = pd.Index(ids).get_indexer(t.mpxn)
    assert (rows >= 0).all() and (cols >= 0).all()
    values = np.full((len(grid), len(ids)), np.nan)
    values[rows, cols] = t.consumption_kwh.to_numpy()
    flagged = np.zeros(values.shape, bool)
    flagged[rows, cols] = (t.is_estimated | t.is_interpolated).to_numpy()
    outlier = pretest_outliers(values, pretest)
    ledger["outlier_readings_pretest_thresholds"] = int(outlier.sum())
    ledger["outlier_readings_in_test"] = int(outlier[~pretest].sum())
    clean = np.where(flagged | outlier, np.nan, values)
    if return_clean_meters:
        # Same membership, duplicate screen, flags and outlier masks as the site benchmark.
        return wall, members.site_code.to_numpy(), clean

    # Type-1 exact zeros from the source extract, for the zero-retained variant.
    z = (
        ds.dataset(EXTERNAL)
        .to_table(
            columns=["mpxn", "datetime", "reading_type", "consumption"],
            filter=ds.field("mpxn").isin(ids)
            & (ds.field("energy_type") == "elec")
            & (ds.field("consumption") == 0)
            & (ds.field("reading_type") == "1"),
        )
        .to_pandas()
    )
    z = z[grid.get_indexer(z.datetime) >= 0]
    zero = np.zeros(values.shape, bool)
    zero[grid.get_indexer(z.datetime), pd.Index(ids).get_indexer(z.mpxn)] = True
    zero &= np.isnan(values)  # the interim table turned these into missing values
    clean0 = np.where(zero, 0.0, clean)

    candidates = sorted(members.site_code.unique())
    member_cols = {s: [ids.index(m) for m in g.series_id] for s, g in members.groupby("site_code")}

    def site_totals(v):
        out = np.full((len(grid), len(candidates)), np.nan)
        for k, s in enumerate(candidates):
            block = v[:, member_cols[s]]
            ok = np.isfinite(block).all(axis=1)
            out[ok, k] = block[ok].sum(axis=1)
        return out

    raw_any = site_totals(values)  # includes estimated readings, as the archive's first screen
    strict = site_totals(clean)
    strict0 = site_totals(clean0)
    lo, hi = pd.Timestamp(DAYS["train"][0]), pd.Timestamp(DAYS["train"][1])
    trained = np.asarray((day >= lo) & (day <= hi))
    keep = (
        (np.isfinite(raw_any[trained]).mean(0) >= 0.85)
        & (np.isfinite(strict[trained]).mean(0) >= 0.85)
        & (np.nanmedian(np.where(trained[:, None], strict, np.nan), axis=0) > 0)
    )
    sites = [s for s, k in zip(candidates, keep, strict=False) if k]
    y = strict[:, keep].astype("float32")
    y0 = strict0[:, keep].astype("float32")
    y[y < 0] = np.nan
    y0[y0 < 0] = np.nan
    ledger["roster_sites"] = len(sites)
    ledger["member_meters"] = int(sum(len(member_cols[s]) for s in sites))
    archive = pd.read_csv(OUT.parent / "hospital_forecast/main/roster.csv").site
    ledger["roster_same_as_archive"] = bool(set(archive) == set(sites))
    ledger["zero_readings_reinstated"] = int((np.isnan(y) & np.isfinite(y0)).sum())

    meta = sites_meta.loc[sites, ["site_use_type", "organisation_name", "commissioning_region"]]
    meta = meta.rename(columns={"organisation_name": "trust", "commissioning_region": "region"})
    meta["inpatient"] = meta.site_use_type.isin(INPATIENT)
    meta["acute"] = meta.site_use_type.isin(ACUTE)
    eric = (
        pd.read_parquet(DATA / "interim/eric_2023_24_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    meta["chp"] = eric.chp_units.reindex(sites).gt(0).to_numpy()
    meta["meters"] = [len(member_cols[s]) for s in sites]
    meta["scale_kwh"] = np.nanmean(np.where(trained[:, None], y, np.nan), axis=0)
    meta.index.name = "site"
    meta = meta.reset_index()
    meta.insert(0, "j", np.arange(len(sites)))
    meta.to_csv(OUT / "roster.csv", index=False)

    holidays = bank_holidays()
    flag = np.asarray(day.isin(holidays))
    change = np.asarray(day.isin(CLOCK_CHANGES))
    np.savez(
        OUT / "panel.npz",
        y=y,
        y0=y0,
        hist=causal_fill(y),
        hist0=causal_fill(y0),
        wall=wall.asi8,
        utc=true_utc(wall.asi8),
        day=day.asi8,
        slot=slot.astype("int8"),
        weekday=wall.dayofweek.to_numpy().astype("int8"),
        holiday=flag.astype("float32"),
        clock_change=change,
    )

    # Cases: every (target day, site) from the first training day to the end of the record.
    days = pd.date_range(DAYS["train"][0], DAYS["test"][1], freq="D")
    first_of_day = pd.Series(np.flatnonzero(slot == 0), index=day[slot == 0])
    counts = np.vstack(
        [np.zeros((1, len(sites)), np.int32), np.cumsum(np.isfinite(y), axis=0, dtype=np.int32)]
    )
    (OUT / "cases").mkdir(exist_ok=True)
    split = np.select(
        [
            days <= DAYS["train"][1],
            (days >= DAYS["validation"][0]) & (days <= DAYS["validation"][1]),
            days >= DAYS["test"][0],
        ],
        ["train", "validation", "test"],
        default="gap",
    )
    for lead in LEADS:
        first = first_of_day.reindex(days).to_numpy()
        last = first_of_day.reindex(days - pd.Timedelta(days=lead)).to_numpy() + ISSUE_SLOT
        assert np.all(first - last - 1 == 15 + 48 * (lead - 1))
        frame = pd.DataFrame(
            {
                "day": np.repeat(days, len(sites)),
                "split": np.repeat(split, len(sites)),
                "j": np.tile(np.arange(len(sites)), len(days)),
                "site": np.tile(sites, len(days)),
                "first": np.repeat(first, len(sites)),
                "last": np.repeat(last, len(sites)),
            }
        )
        frame = frame[frame.split.ne("gap")].reset_index(drop=True)
        lj, fj, jj = frame["last"].to_numpy(), frame["first"].to_numpy(), frame.j.to_numpy()
        week = counts[lj + 1, jj] - counts[lj - 335, jj]
        recent = counts[lj + 1, jj] - counts[lj - 47, jj]
        frame["eligible"] = (week >= 269) & (recent > 0)
        frame["observed"] = counts[fj + 48, jj] - counts[fj, jj]
        frame["clock_change"] = frame.day.isin(CLOCK_CHANGES)
        frame["holiday"] = frame.day.isin(holidays)
        frame["weekday"] = frame.day.dt.dayofweek
        frame["issue"] = frame.day - pd.Timedelta(days=lead) + pd.Timedelta(hours=16, minutes=30)
        # A training or validation target counts only if its day closed before the next split's
        # first issue at this lead (lead-specific embargo).
        val_issue = (
            pd.Timestamp(DAYS["validation"][0])
            - pd.Timedelta(days=lead)
            + pd.Timedelta(hours=16, minutes=30)
        )
        test_issue = (
            pd.Timestamp(DAYS["test"][0])
            - pd.Timedelta(days=lead)
            + pd.Timedelta(hours=16, minutes=30)
        )
        closes = frame.day + pd.Timedelta(days=1)
        frame["usable"] = np.select(
            [frame.split.eq("train"), frame.split.eq("validation")],
            [closes <= val_issue, closes <= test_issue],
            default=True,
        )
        frame.to_parquet(OUT / "cases" / f"d{lead:02d}.parquet", index=False)
        test = frame[frame.split.eq("test")]
        ledger[f"d{lead:02d}"] = {
            "test_cases": int(len(test)),
            "test_eligible": int(test.eligible.sum()),
            "test_eligible_with_scored_slots": int(
                (test.eligible & test.observed.gt(0) & ~test.clock_change).sum()
            ),
            "train_usable_eligible": int(
                (frame.split.eq("train") & frame.usable & frame.eligible).sum()
            ),
            "validation_usable_eligible": int(
                (frame.split.eq("validation") & frame.usable & frame.eligible).sum()
            ),
        }
    (OUT / "ledger.json").write_text(json.dumps(ledger, indent=2, default=str))
    print(json.dumps(ledger, indent=2, default=str))


if __name__ == "__main__":
    main()
