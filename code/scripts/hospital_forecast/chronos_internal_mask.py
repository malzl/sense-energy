"""Paired replay of raw NaN meter histories versus the benchmark's past-only fill."""

import os

import numpy as np
import pandas as pd
from design import DATES, load
from engineered_scores import SitePanel
from horizon_design import LEADS, at_lead, path_for
from horizon_foundation import initialize, predict_manifest
from windows import LENGTH


def forecast(pipe, keys, history):
    q, horizon = predict_manifest("chronos2", pipe, keys, {"hist": history})
    return np.maximum(q, 0), horizon


def score(panel, q):
    scores, blocks = panel.evaluate(q)
    blocks["mae_kwh"] = blocks["site_nmae"]
    scores["mae_kwh"] = panel.estimate("mae_kwh", blocks["mae_kwh"])
    return scores, blocks


def run(study, pipe):
    if not pipe.model.instance_norm.use_arcsinh:
        raise ValueError("This test requires the trained checkpoint's arcsinh scaler.")
    out, issues, a = load(study)
    test = issues[issues.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, a)
    selected = panel.mask.any(axis=1)
    site = test.j.to_numpy()
    prefix = np.vstack(
        [
            np.zeros((1, a["y"].shape[1]), dtype="int32"),
            np.cumsum(~np.isfinite(a["y"]), axis=0, dtype="int32"),
        ]
    )
    results, paired, support, by_site = [], [], [], []
    for lead in LEADS:
        keys = at_lead(test, a, lead)
        end = keys["last"].to_numpy() + 1
        missing = prefix[end, site] - prefix[end - LENGTH, site]
        archive = np.load(path_for(out, "chronos2_load", lead), mmap_mode="r")
        # Forecast in the same manifest order and batch boundaries as publication
        # archives. Re-run both arms to isolate the effect of replacing imputations.
        filled, horizon = forecast(pipe, keys, a["hist"])
        native, raw_horizon = forecast(pipe, keys, a["y"])
        if horizon != raw_horizon:
            raise ValueError("The forecast horizons differ.")
        if not np.array_equal(filled[missing == 0], native[missing == 0]):
            raise ValueError("Forecasts for identical gap-free inputs differ.")
        archive_delta = np.abs(archive[panel.mask] - filled[panel.mask])
        for group, take in [
            ("scheduled", selected),
            ("0", selected & (missing == 0)),
            ("1_to_33", selected & (missing >= 1) & (missing <= 33)),
            ("34_plus", selected & (missing >= 34)),
        ]:
            support.append(
                dict(
                    lead=lead,
                    group=group,
                    forecast_steps=horizon,
                    issue_windows=int(take.sum()),
                    sites=test.loc[take, "site"].nunique(),
                    dates=test.loc[take, "day"].nunique(),
                    rows=int(panel.mask[take].sum()),
                    history_missing_median=np.median(missing[take]) if take.any() else np.nan,
                    history_missing_max=np.max(missing[take]) if take.any() else np.nan,
                    scheduled_archive_max_abs_kwh=float(archive_delta.max()),
                    scheduled_archive_exact_fraction=np.mean(archive_delta == 0),
                )
            )
            if not take.any():
                continue
            p = panel if group == "scheduled" else SitePanel(test, a, selection=take)
            arms = {}
            for name, grid in (("causal_fill", filled), ("native_mask", native)):
                metrics, arms[name] = score(p, grid)
                results.append(dict(lead=lead, group=group, model=name, **metrics))
            paired.extend(
                dict(lead=lead, group=group, contrast="native_mask_minus_causal_fill", **cmp)
                for cmp in p.compare(arms["native_mask"], arms["causal_fill"])
            )
            for j, site_name in enumerate(p.names):
                n = p.n[:, j].sum()
                y_total = p.total[:, j].sum()
                record = dict(
                    lead=lead,
                    group=group,
                    site=site_name,
                    observed_halfhours=int(n),
                    actual_mean_kwh=y_total / n,
                )
                for name, denominator in (
                    ("site_nmae", y_total),
                    ("site_ncrps", y_total),
                    ("coverage80", n),
                ):
                    if denominator > 0:
                        for arm, blocks in arms.items():
                            record[f"{arm}_{name}"] = 100 * blocks[name][:, j].sum() / denominator
                by_site.append(record)
        print(study, "D", lead, "scored", int(selected.sum()), "matched origins", flush=True)
    dst = out / "chronos_internal"
    dst.mkdir(exist_ok=True)
    for name, records in (
        ("scores", results),
        ("paired", paired),
        ("support", support),
        ("per_site", by_site),
    ):
        file = dst / f"missing_{name}.csv"
        tmp = file.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(file)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = initialize("chronos2")
    for cohort in DATES:
        run(cohort, model)
