"""Chronological case definitions. Read IDs and observation counts only, never outcomes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "results/experiments/hospital_forecast_v2"
FIRST = "2025-06-01"
LAST = "2026-05-08"
PUBLIC = {
    "entsoe/30T": (6, "2019-01-01", "2019-12-30"),
    "ercot/1H": (8, "2020-09-01", "2021-08-31"),
}
SALT = "icml27-sense-retrospective-transfer-v1"


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def reserved(trust):
    groups = sorted(set(trust), key=lambda name: sha(SALT + "\n" + name))
    return np.isin(np.asarray(trust), groups[:4])


def build(roster, ledger):
    roster = roster.sort_values("j")
    assert len(roster) == 77 and roster.trust.nunique() == 18 and roster.site.nunique() == 77
    assert np.array_equal(roster.j, np.arange(77)) and not roster.trust.isna().any()
    hold = reserved(roster.trust)
    binding = sha("".join(f"{r.j},{r.site},{r.trust}\n" for r in roster.itertuples()))
    days = pd.date_range(FIRST, LAST)
    test = ledger.loc[ledger.day.between(FIRST, LAST)].sort_values(["day", "j"])
    assert np.array_equal(test.j, np.tile(roster.j, len(days)))
    assert np.array_equal(test.day, np.repeat(days, len(roster)))
    if "site" in test:
        assert np.array_equal(test.site, np.tile(roster.site, len(days)))
    usable = test.eligible & ~test.clock_change & (test.observed == 48)
    index = test.loc[usable, ["day", "j"]].copy()
    index["transfer"] = hold[index.j]
    return binding, index


def digest(index):
    return sha(
        "".join(
            f"{r.day.date().isoformat()},{r.j},1,{int(r.transfer)}\n" for r in index.itertuples()
        )
    )


def public_digest():
    return sha(
        "".join(
            f"{label},{day.date().isoformat()},{j},1\n"
            for label, (n, start, stop) in PUBLIC.items()
            for day in pd.date_range(start, stop)
            for j in range(n)
        )
    )


def previous():
    roster = pd.read_csv(OLD / "roster.csv", usecols=["j", "site", "trust"])
    cases = pd.read_parquet(
        OLD / "cases/d01.parquet",
        columns=["day", "j", "site", "eligible", "observed", "clock_change"],
    )
    binding, index = build(roster, cases)
    print("Roster hash", binding)
    print("SENSE case hash", digest(index))
    print("Public schedule", public_digest())
    print("SENSE calendar", len(pd.date_range(FIRST, LAST)) * 77)
    print("SENSE complete eligible", len(index), index.day.nunique(), index.j.nunique())
    print("Trust subset sites and cases", reserved(roster.trust).sum(), index.transfer.sum())


if __name__ == "__main__":
    previous()
