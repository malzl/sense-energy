"""Evaluate Timestral and T0-gamma on the frozen trust-transfer schedule."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from historical_battery_ceiling import complete_day_ceilings, evaluate

from sense_energy.analysis.trust_transfer import score_transfer, summarise_transfer
from sense_energy.config import REPORTS_DIR, load_config
from sense_energy.experiments.external import WORKER, interpreter
from sense_energy.experiments.trust_transfer import (
    OUTPUT,
    calibration_rows,
    schedule,
    transfer_subgroups,
)
from sense_energy.experiments.trust_transfer_data import (
    WINDOWS,
    case_eligibility,
    load_transfer_panel,
)
from sense_energy.experiments.trust_transfer_pooled import interval_score

OUT = REPORTS_DIR / "foundation_comparison"
MODELS = ("timestral", "t0gamma")


def run():
    config = load_config("code/configs/experiments/poc.yaml")
    panel = load_transfer_panel()
    kw = panel.actual * 2
    sched = schedule(panel)
    origins = sched["calibrate"] + sched["test"]
    test = kw.index[np.concatenate([o.target_pos for o in sched["test"]])]
    first = sched["test"][0]
    power = 0.2 * kw.iloc[first.history_start[2] : first.history_stop].mean()
    trust = panel.cohort.loc[kw.columns, "trust_id"]
    OUT.mkdir(parents=True, exist_ok=True)
    predictions, cal_rows, native_rows = {}, [], []
    values = kw.to_numpy(dtype="float32")
    for weeks in WINDOWS:
        allowed = case_eligibility(panel, origins, (weeks,)).to_numpy()
        ctx, coords = [], []
        width = max(o.history_stop - o.history_start[weeks] for o in origins)
        lead = max(int(o.target_pos[-1] - o.history_stop + 1) for o in origins)
        for o, mask in zip(origins, allowed, strict=True):
            block = values[o.history_start[weeks] : o.history_stop, mask].T
            ctx.append(np.pad(block, ((0, 0), (width - block.shape[1], 0)), constant_values=np.nan))
            coords.append((np.flatnonzero(mask), o.target_pos - o.history_stop))
        scale = pd.read_parquet(OUTPUT / f"scale_{weeks}w.parquet")
        index = kw.index[np.concatenate([o.target_pos for o in origins])]
        assert scale.index.equals(index) and scale.columns.equals(kw.columns)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            np.savez(
                path / "tasks.npz",
                contexts=np.concatenate(ctx),
                horizon=lead,
                quantiles=[0.1, 0.5, 0.9],
            )
            for model in MODELS:
                method = f"{model}_{weeks}w"
                cache = OUT / f"{method}.parquet"
                if not cache.exists():
                    subprocess.run(
                        [
                            interpreter(config["external_models"][model]),
                            str(WORKER),
                            "--model",
                            model,
                            "--input",
                            str(path / "tasks.npz"),
                            "--output",
                            str(path / "out.npz"),
                            "--batch-size",
                            "64",
                        ],
                        check=True,
                        env={**os.environ, "HF_HUB_OFFLINE": "1"},
                    )
                    q = np.load(path / "out.npz")["quantiles"]
                    arr = np.full((len(index), len(kw.columns), 3), np.nan, dtype="float32")
                    pos = 0
                    for i, (ids, steps) in enumerate(coords):
                        arr[i * 48 : (i + 1) * 48, ids] = q[pos : pos + len(ids)][
                            :, steps
                        ].transpose(1, 0, 2)
                        pos += len(ids)
                    assert pos == len(q)
                    columns = pd.MultiIndex.from_product([kw.columns, ["q10", "q50", "q90"]])
                    tmp = cache.with_suffix(".partial")
                    pd.DataFrame(
                        arr.reshape(len(index), -1), index=index, columns=columns
                    ).to_parquet(tmp)
                    tmp.replace(cache)
                wide = pd.read_parquet(cache)
                if not wide.index.equals(index):
                    raise ValueError(f"Unexpected scheduled times in {cache}")
                fc = wide.xs("q50", level=1, axis=1)
                if not fc.columns.equals(kw.columns):
                    raise ValueError(f"Unexpected roster in {cache}")
                assert np.array_equal(fc.notna().to_numpy(), np.repeat(allowed, 48, axis=0))
                predictions[method] = fc.loc[test]
                lo, hi = (wide.xs(q, level=1, axis=1).loc[test] for q in ("q10", "q90"))
                obs = kw.loc[test]
                valid = obs.notna() & lo.notna() & hi.notna()
                hits = ((lo <= obs) & (obs <= hi)).where(valid).sum()
                native_rows.extend(
                    dict(
                        method=method, site=site, slots=int(valid[site].sum()), hits=int(hits[site])
                    )
                    for site in kw.columns
                )

                cal = index.difference(test)
                for group in trust.unique():
                    dst = trust == group
                    ev = interval_score(
                        kw.loc[cal, ~dst].to_numpy(),
                        fc.loc[cal, ~dst].to_numpy(),
                        scale.loc[cal, ~dst].to_numpy(),
                        kw.loc[test, dst].to_numpy(),
                        fc.loc[test, dst].to_numpy(),
                        scale.loc[test, dst].to_numpy(),
                    )
                    cal_rows.extend(calibration_rows(method, kw.columns[dst], group, ev))
        predictions[f"chronos_{weeks}w"] = pd.read_parquet(OUTPUT / f"chronos2_{weeks}w.parquet")[
            "q50"
        ].loc[test]
        for baseline in ("profile", "pooled_gbm"):
            predictions[f"{baseline}_{weeks}w"] = pd.read_parquet(
                OUTPUT / f"{baseline}_{weeks}w.parquet"
            ).loc[test]
    result = score_transfer(
        kw.loc[test],
        predictions,
        trust,
        {},
        power,
        split="test",
        direct_peaks=pd.read_parquet(OUTPUT / "direct_peaks.parquet"),
    )
    sites_by_day = result["battery_days"]
    start = (
        kw.index[first.history_start[max(WINDOWS)]]
        .tz_convert("Europe/London")
        .tz_localize(None)
        .normalize()
    )
    ceilings = complete_day_ceilings(
        kw, power.to_numpy(), start, sched["test"][-1].target_day - pd.DateOffset(days=1)
    )
    ceiling_results = {}
    for weeks in WINDOWS:
        for model in MODELS:
            name = f"{model}_{weeks}w"
            reference = sites_by_day.loc[sites_by_day.method.eq(name)]
            ceiling_results[name] = evaluate(
                kw, sched["test"], power.to_numpy(), ceilings, reference, weeks, model
            )
    (OUT / "transfer_historical_ceiling.json").write_text(
        json.dumps(ceiling_results, indent=2, allow_nan=False) + "\n"
    )
    for name in ("summary", "paired", "site_scores", "trust_scores"):
        result[name].to_csv(OUT / f"transfer_{name}.csv", index=False)
    original = panel.cohort.loc[panel.cohort.in_poc, "trust_id"]
    new_sites = result["site_scores"].loc[lambda df: ~df.trust.isin(original)]
    new_peaks = result["trust_scores"].loc[lambda df: ~df.trust.isin(original)]
    multi = set(trust.value_counts().loc[lambda n: n > 1].index)
    transfer_subgroups(panel.cohort, result["site_scores"], result["trust_scores"], multi).to_csv(
        OUT / "transfer_subgroups.csv", index=False
    )
    new_trusts, _ = summarise_transfer(new_sites, new_peaks, multi)
    new_trusts.to_csv(OUT / "transfer_additional_trusts.csv", index=False)
    pd.DataFrame(native_rows).to_csv(OUT / "transfer_native_intervals.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "transfer_calibration.csv", index=False)
    (OUT / "transfer_summary.json").write_text(
        result["summary"].to_json(orient="records", indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
