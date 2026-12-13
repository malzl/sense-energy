"""Forecast the 91 original sites jointly at each issue without sharing across origins."""

import sys

import numpy as np
import pandas as pd
import torch
from fm_worker import load_new_model

from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import poc
from sense_energy.experiments.forecast_probe import setup
from sense_energy.experiments.zero_shot import _assemble, contexts_for


def run(family, stratify=False):
    cfg, panel = setup()
    origins = poc.make_origins(
        panel, cfg, cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"]
    )
    keys, x, h = contexts_for(panel, origins, cfg)
    model = load_new_model(family)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    levels = cfg["quantiles"]
    values = []
    groups = [np.arange(len(panel.sites))]
    label = family + "_joint"
    if stratify:
        # Each model associates covariate rows with the entire group. Two CHP
        # strata allow peers to share the known flag without losing site ownership.
        share = (
            pd.read_csv(REPORTS_DIR / "chp_dispatch/classification.csv")
            .set_index("site_code")
            .chp_share.reindex(panel.sites)
            .fillna(0)
        )
        groups = [np.flatnonzero(mask) for mask in (share <= 0, share > 0)]
        label += "_chp_strata"
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"),
    ):
        for row in x.reshape(len(origins), len(panel.sites), -1):
            result = np.empty((len(panel.sites), h, len(levels)), dtype=np.float32)
            for members in groups:
                ctx = torch.as_tensor(row[members], device=device).unsqueeze(0)
                if family == "timestral":
                    f = model.forecast(ctx, prediction_length=h)
                    q = torch.stack([f.quantile(v)[0] for v in levels], dim=-1)
                else:
                    q = model.predict(ctx, horizon=h, quantile_levels=levels).quantiles[0]
                if q.shape != (len(members), h, len(levels)) or not torch.isfinite(q).all():
                    raise ValueError("Invalid cross-site forecast")
                result[members] = q.float().cpu().numpy()
            values.append(result)
    q = np.concatenate(values)
    frame = _assemble(label, keys, q, q[:, :, levels.index(0.5)], panel, levels)
    out = REPORTS_DIR / "foundation_comparison"
    frame.to_parquet(out / f"{label}.parquet", index=False)
    _, table, _ = poc.score(frame, panel, levels)
    table.dropna(axis=1, how="all").to_csv(out / f"{label}_scores.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1], "--chp-strata" in sys.argv)
