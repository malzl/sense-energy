"""Replay benchmark weather contrasts at the completed-interval cutoff, including a Chronos zero-row control."""

import argparse

import numpy as np
import pandas as pd
import torch

from sense_energy.compute import autocast, select_device
from sense_energy.config import REPORTS_DIR, load_config
from sense_energy.experiments import poc
from sense_energy.experiments.fm_covariates import CovariateWindows
from sense_energy.experiments.zero_shot import _to_array, contexts_for
from sense_energy.models.foundation import load_chronos2


def main(family, check_original=False):
    dest = REPORTS_DIR / "forecast_audit"
    dest.mkdir(exist_ok=True)
    cfg = load_config("code/configs/experiments/poc.yaml")
    cfg["data_lag_periods"] = 0 if check_original else 1
    panel = poc.load_panel(cfg)
    origins = poc.make_origins(
        panel, cfg, cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"]
    )
    if check_original:
        from sense_energy.experiments.external import run_external
        from sense_energy.experiments.zero_shot import run_chronos2

        selection = origins[::17]
        f = (
            run_chronos2(panel, selection, cfg, "ifs")
            if family == "chronos2"
            else run_external(panel, selection, cfg, family, "ifs")
        )
        keys = ["target", "site_code", "origin"]
        archive = pd.read_parquet(
            REPORTS_DIR / "poc" / f"forecasts_{family}_ifs.parquet", columns=[*keys, "point"]
        ).set_index(keys)
        score = f.set_index(keys)[["point"]].join(archive, rsuffix="_old", validate="one_to_one")
        assert score.notna().all().all()
        y = (
            panel.y_raw[panel.sites]
            .rename_axis(index="target", columns="site_code")
            .stack()
            .rename("y")
        )
        score = score.join(y).dropna()
        diff = (score.point - score.y).abs() - (score.point_old - score.y).abs()
        scale = score.y.groupby("site_code").sum()
        out = dict(
            family=family,
            origins=len(selection),
            scored=len(score),
            pct_identical=100 * score.point.eq(score.point_old).mean(),
            mean_absolute_change_pct=(
                100 * (score.point - score.point_old).abs().groupby("site_code").sum() / scale
            ).mean(),
            score_change_pp=(100 * diff.groupby("site_code").sum() / scale).mean(),
        )
        pd.DataFrame([out]).to_csv(dest / f"same_cutoff_check_{family}.csv", index=False)
        return
    if family != "chronos2":
        from sense_energy.experiments.external import run_external

        frames = []
        for arm in ["base", "degrees"]:
            cfg["covariates"]["degree_hours"] = arm == "degrees"
            frame = run_external(panel, origins, cfg, family, "ifs")
            frames.append(frame[["origin", "site_code", "target", "point"]].assign(arm=arm))
            print(family, arm, len(frame), flush=True)
        pd.concat(frames, ignore_index=True).to_parquet(
            dest / f"completed_interval_{family}.parquet", index=False
        )
        return
    keys, x, horizon = contexts_for(panel, origins, cfg)
    device = select_device()
    pipe = load_chronos2(device)
    cw = CovariateWindows(cfg, panel, "ifs")
    site_idx = {site: i for i, site in enumerate(panel.sites)}
    frames, sparsity = [], []
    for start in range(0, len(keys), 512):
        batch = keys[start : start + 512]
        windows = [cw.window(o, site_idx[s], s, x.shape[1], horizon) for o, s in batch]
        for arm in ["base", "degrees", "zeros"]:
            inputs = []
            for i, (past, future) in enumerate(windows):
                past, future = dict(past), dict(future)
                if arm != "base":
                    for d in (past, future):
                        t = d["t2m"]
                        d["hdh15_5"] = (
                            0.5 * np.maximum(15.5 - t, 0) if arm == "degrees" else np.zeros_like(t)
                        )
                        d["cdh18"] = (
                            0.5 * np.maximum(t - 18, 0) if arm == "degrees" else np.zeros_like(t)
                        )
                    if arm == "degrees":
                        o, site = batch[i]
                        sparsity.append(
                            dict(
                                origin=o.origin_time,
                                site=site,
                                zero_past_cdd=not past["cdh18"].any(),
                                zero_future_cdd=not future["cdh18"].any(),
                                zero_past_hdd=not past["hdh15_5"].any(),
                                zero_future_hdd=not future["hdh15_5"].any(),
                            )
                        )
                inputs.append(
                    dict(target=x[start + i], past_covariates=past, future_covariates=future)
                )
            with autocast(device):
                quantiles, point = pipe.predict_quantiles(
                    inputs,
                    prediction_length=horizon,
                    quantile_levels=cfg["quantiles"],
                    batch_size=256,
                )
            q, f = _to_array(quantiles, torch), _to_array(point, torch)
            for i, (o, s) in enumerate(batch):
                k = o.target_pos - o.origin_pos - 1
                frames.append(
                    pd.DataFrame(
                        dict(
                            origin=o.origin_time,
                            site_code=s,
                            target=panel.index[o.target_pos],
                            arm=arm,
                            point=f[i, k],
                            raw_crossing=(np.diff(q[i, k], axis=1) < 0).any(axis=1),
                        )
                    )
                )
        print(start + len(batch), "/", len(keys), flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(
        dest / "completed_interval_chronos.parquet", index=False
    )
    pd.DataFrame(sparsity).to_csv(dest / "thermal_channel_support.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "family", nargs="?", default="chronos2", choices=["chronos2", "timestral", "t0gamma"]
    )
    parser.add_argument("--check-original", action="store_true")
    args = parser.parse_args()
    main(args.family, args.check_original)
