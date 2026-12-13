"""Prepare a donor-only tabular benchmark and score it against the frozen transfer forecasts.

Use the project interpreter for prepare and score. Run tabular_transfer_worker.py
with causilo==1.5.1, structured-data-models==0.3.0 and torch==2.13.0.
"""

import argparse
import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from sense_energy.analysis.trust_transfer import score_transfer, summarise_transfer
from sense_energy.config import INTERIM_DIR, REPORTS_DIR
from sense_energy.experiments.trust_transfer import OUTPUT, schedule
from sense_energy.experiments.trust_transfer_data import (
    WINDOWS,
    case_eligibility,
    load_transfer_panel,
)
from sense_energy.experiments.trust_transfer_pooled import site_blocks

OUT = REPORTS_DIR / "tabular_transfer"
CONTEXT_ROWS = 2048
SEED = 20261126


def prepare(thermal=False):
    dest = REPORTS_DIR / "thermal_weather/tabular_transfer" if thermal else OUT
    panel = load_transfer_panel()
    sched = schedule(panel)
    kw = panel.actual * 2
    trusts = panel.cohort.loc[kw.columns, "trust_id"].to_numpy()
    assert max(o.target_pos[-1] for o in sched["fit"]) < sched["test"][0].history_start[12]
    for weeks in WINDOWS:
        origins = sched["fit"] + sched["test"]
        eligible = case_eligibility(panel, origins, (weeks,))
        block = site_blocks(kw, origins, eligible, weeks)
        if thermal:
            # Each target half-hour carries the previous day's 00 UTC control forecast.
            paths = sorted((INTERIM_DIR / "thermal").glob("issued_temp_*.parquet"))
            if not paths:
                raise FileNotFoundError(
                    "Build the issued thermal panel before preparing donor folds"
                )
            temp = (
                pd.concat([pd.read_parquet(p) for p in paths])
                .reindex(index=block.index, columns=block.sites)
                .to_numpy(dtype="float32")
            )
            degrees = np.stack(
                [0.5 * np.maximum(15.5 - temp, 0), 0.5 * np.maximum(temp - 18, 0)], axis=-1
            )
            # Degree-hours are nonnegative. Reserve -1 for missing issued values.
            block.x = np.concatenate([block.x, np.nan_to_num(degrees, nan=-1.0)], axis=-1)
        split = 48 * len(sched["fit"])
        path = dest / f"{weeks}w"
        path.mkdir(parents=True, exist_ok=True)
        for fold, trust in enumerate(np.unique(trusts)):
            targets = np.flatnonzero(trusts == trust)
            train_time, train_site = np.where(np.isfinite(block.y[:split]) & (trusts != trust))
            rng = np.random.default_rng([SEED, fold])
            rows = rng.choice(len(train_time), CONTEXT_ROWS, replace=False)
            t, s = train_time[rows], train_site[rows]
            assert not np.any(trusts[s] == trust)
            scale = block.scale[split:, targets]
            mask = np.isfinite(scale)
            # Query inputs depend only on eligibility and issue-time features.
            # No query outcomes or post-issue observations go to the model worker.
            np.savez(
                path / f"fold_{fold:02}.npz",
                x=block.x[t, s],
                y=block.y[t, s],
                query=block.x[split:][:, targets][mask],
                scale=scale[mask],
                positions=np.flatnonzero(mask),
                sites=targets,
                trust=trust,
            )
        print(f"Prepared {weeks}-week folds", flush=True)


def score(thermal=False):
    dest = REPORTS_DIR / "thermal_weather/tabular_transfer" if thermal else OUT
    panel = load_transfer_panel()
    origins = schedule(panel)["test"]
    kw = panel.actual * 2
    index = kw.index[np.concatenate([o.target_pos for o in origins])]
    actual = kw.loc[index]
    trust = panel.cohort.loc[kw.columns, "trust_id"]
    first = origins[0]
    hardware = 0.2 * kw.iloc[first.history_start[2] : first.history_stop].mean()
    predictions = {}
    for weeks in WINDOWS:
        path = dest / f"{weeks}w"
        suffix = f"{weeks}w"
        chronos = pd.read_parquet(OUTPUT / f"chronos2_{suffix}.parquet")["q50"].loc[index]
        predictions[f"chronos2_{suffix}"] = chronos
        for name in ("pooled_gbm", "profile"):
            predictions[f"{name}_{suffix}"] = pd.read_parquet(
                OUTPUT / f"{name}_{suffix}.parquet"
            ).loc[index]
        for name in ("timestral", "t0gamma"):
            wide = pd.read_parquet(
                REPORTS_DIR / "foundation_comparison" / f"{name}_{suffix}.parquet"
            )
            predictions[f"{name}_{suffix}"] = wide.xs("q50", axis=1, level=1).loc[index]
        trees = pd.read_csv(OUTPUT / f"folds_{suffix}.csv").set_index("heldout_trust").trees
        model_names = ("causilo", "kumo", "gbm_matched")
        variants = [(n, path, "_degrees" if thermal else "") for n in model_names]
        if thermal:
            variants.extend((n, OUT / suffix, "") for n in model_names)
        for name, fold_path, tag in variants:
            fc = pd.DataFrame(np.nan, index=index, columns=kw.columns)
            for fold, group in enumerate(np.unique(trust)):
                stem = f"fold_{fold:02}"
                with np.load(fold_path / f"{stem}.npz") as data:
                    sites = data["sites"]
                    assert (trust.iloc[sites] == group).all()
                    if name == "gbm_matched":
                        # Tree count came from the existing donor-only validation fold.
                        booster = lgb.train(
                            dict(
                                objective="regression_l1",
                                learning_rate=0.08,
                                num_leaves=31,
                                min_data_in_leaf=80,
                                max_bin=63,
                                num_threads=2,
                                deterministic=True,
                                force_col_wise=True,
                                verbosity=-1,
                                seed=17,
                            ),
                            lgb.Dataset(data["x"], label=data["y"]),
                            num_boost_round=int(trees.loc[group]),
                        )
                        p = booster.predict(data["query"], num_threads=2)
                    else:
                        digest = hashlib.sha256(
                            (fold_path / f"{stem}.npz").read_bytes()
                        ).hexdigest()
                        if name == "causilo":
                            digest += "-1.5-light-cached"
                        assert (fold_path / f"{name}_{stem}.sha256").read_text() == digest
                        p = np.load(fold_path / f"{name}_{stem}.npy")
                    assert p.shape == data["scale"].shape and np.isfinite(p).all()
                    a = np.full((len(index), len(sites)), np.nan)
                    a.flat[data["positions"]] = np.maximum(0, p) * data["scale"]
                    fc.iloc[:, sites] = a
            assert fc.notna().equals(chronos.notna())
            predictions[f"{name}{tag}_{suffix}"] = fc
    result = score_transfer(
        actual,
        predictions,
        trust,
        {},
        hardware,
        split="test",
        direct_peaks=pd.read_parquet(OUTPUT / "direct_peaks.parquet"),
    )
    original = panel.cohort.loc[panel.cohort.in_poc, "trust_id"]
    sites = result["site_scores"].loc[lambda df: ~df.trust.isin(original)]
    peaks = result["trust_scores"].loc[lambda df: ~df.trust.isin(original)]
    multi = set(trust.value_counts().loc[lambda n: n > 1].index)
    new_summary, _ = summarise_transfer(sites, peaks, multi)
    new_summary.to_csv(dest / "additional_trusts.csv", index=False)
    metrics = ["site_nmae_pct", "peak_nmae_pct", "timing_mae_hours", "battery_captured_pct"]
    aggregate = result["summary"]
    reported = aggregate.loc[aggregate.scope.eq("all") & aggregate.metric.isin(metrics)]
    reported.to_json(dest / "transfer_results.json", orient="records", indent=2)
    for name in ("summary", "paired"):
        result[name].to_csv(dest / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    parser.add_argument("--thermal", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.thermal)
    else:
        score(args.thermal)
