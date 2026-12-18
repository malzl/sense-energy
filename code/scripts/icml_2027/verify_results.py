"""Verify aggregate record integrity before typesetting. No access to private readings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from split import ROOT, public_digest

HERE = Path(__file__).parent
WHERE = ROOT / "results/experiments/icml_2027"
TRIALS = WHERE / "evaluation"
SOURCES = ("sense", "uci", "noaa")
SEEDS = {"mean", "137", "269", "521"}


def check(v, name):
    if not v:
        raise ValueError(f"Check failed for {name}")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(tag):
    entry = json.loads((TRIALS / (tag + ".json")).read_text())
    for k, h in entry["inputs"].items():
        p = ROOT / k if k.endswith(".md") else HERE / (k + ".py")
        check(sha(p) == h, k)
    for k, h in entry["outputs"].items():
        check(sha(TRIALS / k) == h, k)
    return entry["records"]


def numeric(t):
    return np.isfinite(t.select_dtypes(include=np.number).to_numpy()).all()


def strict(tab, keys):
    check(not tab.duplicated(keys).any(), "duplicate result")
    check(numeric(tab), "finite results")
    check((tab.low <= tab.high).all(), "ordered interval")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1.0e-8, atol=2.0e-10)


def verify():
    lock = (ROOT / "TEST_LOCK.md").read_text()
    record = []
    for src in SOURCES:
        (r,) = get(src)
        if src in ["sense", "noaa"]:
            check(r["hash"] in lock, src + " ledger")
        if src == "sense":
            check(
                (r["rows"], r["grid"], r["sites"], r["groups"]) == (23467, 843, 77, 18),
                "SENSE population",
            )
        if src == "noaa":
            check((r["rows"], r["sites"]) == (201, 61), "NOAA population")
        if src == "uci":
            check(r["sites"] == 323, "UCI population")
        check(r["intervention"] + r["external"] <= r["grid"] <= r["rows"], "schedule")
        c = pd.read_csv(TRIALS / f"{src}_contrast.csv", dtype={"seed": str})
        strict(c, ["seed", "metric", "dose", "contrast"])
        check(set(c.seed) == SEEDS and set(c.dose) == {1, 4, 16}, "plans")
        check((c.cases == r["intervention"]).all(), "trial size")
        check((c.series == r["trial_sites"]).all(), "trial roster")
        check(
            (c.positive_groups <= c.groups).all() and (c.positive_series <= c.series).all(),
            "counts",
        )
        v = c.loc[c.metric != "crps_revision_pct"].pivot(
            index=["seed", "dose", "metric"], columns="contrast", values="estimate"
        )
        check(len(v) == 48 and numeric(v), "coverage of all metrics")
        close(v.loc["mean"], v.drop("mean").groupby(level=["dose", "metric"]).mean())
        close(v.interaction, v.early_difference - v.late_difference)
        close(v.interaction, v.exact_difference + v.revision_prior_early - v.revision_prior_late)
        for k in ["prior_early", "exact_early", "prior_late", "exact_late"]:
            close(v["revision_" + k], v[k + "_early_score"] - v[k + "_late_score"])
        trials = c.loc[(c.metric == "crps") & c.dose.isin([4, 16])]
        for contrast, sign in [
            ("revision_prior_early", 1),
            ("revision_exact_early", -1),
            ("revision_exact_late", 1),
        ]:
            a = trials.loc[trials.contrast == contrast]
            check(
                len(a) == 8 and (sign * a.estimate > 0).all(), "both signs of the reported reversal"
            )
        # This is an assertion about the reported conclusion, never a filter.
        same = trials.loc[
            (trials.seed == "mean") & (trials.dose == 16) & (trials.contrast == "exact_difference")
        ]
        check(
            len(same) == 1 and (same.positive_series == same.series).all(),
            "strict signs for origin swaps",
        )
        a = pd.read_csv(TRIALS / f"{src}_diagnostics.csv", dtype={"seed": str})
        check(len(a) == 72 and a.auc.between(0, 1).all(), "AUROC")
        check(not a.duplicated(["seed", "target", "method", "dose"]).any(), "diagnostic count")
        record.append(r)
    for r in get("regional"):
        check(r["schedule"] == public_digest() and public_digest() in lock, "regional dates")
        record.append(r)
    for r in record:
        key = r["source"].split("/")[0]
        f = pd.read_csv(TRIALS / f"{key}_reference.csv")
        strict(f, ["sample", "origin", "metric"])
        check((f.loc[f["sample"] == "all_frozen", "cases"] == r["rows"]).all(), "reference size")
        q = f.pivot(index=["sample", "metric"], columns="origin", values="estimate")
        close(q.early - q.late, q.revision)
        if r.get("external", 0):
            close(
                q.loc["transfer_frozen"] - q.loc["transfer_adapted"],
                q.loc["transfer_frozen_minus_adapted"],
            )
        print(key, r["rows"], r.get("intervention", 0), r.get("external", 0))
    return record


def original_bindings():
    """Compare to the independent record saved after the first evaluation."""
    manifest = json.loads((HERE / "record.json").read_text())
    inputs = manifest.pop("inputs")
    for src, r in manifest.items():
        replay = json.loads((TRIALS / (src + ".json")).read_text())
        check(replay["inputs"] == inputs, src + " analysis source hashes")
        check(replay["records"] == r["records"], src + " original population")
        check(replay["outputs"] == r["outputs"], src + " exact aggregate digests")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--exact", action="store_true", help="Require identical CSV file bytes")
    opt = args.parse_args()
    verify()
    if opt.exact:
        original_bindings()
        print("Exact match to the original evaluation record.")
