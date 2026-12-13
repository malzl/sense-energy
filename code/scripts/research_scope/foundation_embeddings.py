"""Frozen context representations on the Chronos/JEPA windows and original site folds."""

import sys

import numpy as np
import pandas as pd

from sense_energy.analysis import jepa_probe as probe
from sense_energy.config import PROCESSED_DIR, REPORTS_DIR

OUT = REPORTS_DIR / "foundation_comparison"


def embed(family):
    import torch
    from fm_worker import load_new_model

    model = load_new_model(family)
    net = model.model if family == "timestral" else model
    patch_size = model.patch_size
    length = probe.CHRONOS_WINDOW_HOURS
    n_patches = (length + patch_size - 1) // patch_size
    context_states = []

    def capture(layer, inputs, output):
        if output.ndim != 3 or output.shape[1] < n_patches:
            raise ValueError(f"Unexpected encoder shape {output.shape}")
        context_states.append(output[:, :n_patches].float().mean(dim=1).cpu().numpy())

    handle = net.transformer.register_forward_hook(capture)
    output = {}
    wide = (
        pd.read_parquet(PROCESSED_DIR / "elec/site/wide_raw.parquet")
        .resample("1h")
        .sum(min_count=2)
    )
    starts = np.linspace(0, len(wide) - length, probe.CHRONOS_WINDOWS).astype(int)
    try:
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()),
        ):
            for site in wide:
                series = wide[site].to_numpy(np.float32)
                windows = [
                    series[s : s + length]
                    for s in starts
                    if np.isfinite(series[s : s + length]).mean() > 0.95
                ]
                if not windows:
                    continue
                x = np.stack(windows)
                x = np.where(np.isfinite(x), x, np.nanmean(x, axis=1, keepdims=True))
                x = x / np.maximum(x.mean(axis=1, keepdims=True), 1.0e-6)
                context_states.clear()
                if family == "timestral":
                    model.forecast(x, prediction_length=1, symmetric_averaging=False)
                else:
                    model.predict(x, horizon=1, quantile_levels=[0.5])
                if len(context_states) != 1 or len(context_states[0]) != len(x):
                    raise ValueError("Expected one embedding per historical window")
                output[site] = context_states[0].mean(axis=0)
    finally:
        handle.remove()
    table = pd.DataFrame.from_dict(output, orient="index").rename_axis("site_code")
    reference = pd.read_parquet(probe.OUT_DIR / "chronos_embeddings.parquet")
    if set(table.index) != set(reference.index) or not np.isfinite(table.to_numpy()).all():
        raise ValueError("Embedding cohort differs from the original teacher probe")
    table.columns = [f"e{i}" for i in range(table.shape[1])]
    table.to_parquet(OUT / f"{family}_embeddings.parquet")


def score(family):
    features = pd.read_csv(probe.hd.OUT_DIR / "site_features.csv").set_index("site_code")
    desc = pd.read_csv(probe.hd.OUT_DIR / "site_descriptors.csv").set_index("site_code")
    x = pd.read_parquet(OUT / f"{family}_embeddings.parquet")
    reps = {
        family: x,
        family + " + signature": x.join(features[probe.hcm.SIGNATURE], how="inner"),
        family + " + observables": x.join(
            probe.hcm.site_covariates(desc, features, signature=False), how="inner"
        ),
    }
    probe.probe_classification(reps, desc).to_csv(
        OUT / f"{family}_embedding_classes.csv", index=False
    )
    probe.clusters(reps, features, desc, names=[family]).to_csv(
        OUT / f"{family}_embedding_clusters.csv", index=False
    )
    for backend in ("ridge", "tabpfn"):
        probe.probe(reps, features, models=[backend]).to_csv(
            OUT / f"{family}_embedding_{backend}.csv", index=False
        )


if __name__ == "__main__":
    (score if sys.argv[-1] == "--score" else embed)(sys.argv[1])
