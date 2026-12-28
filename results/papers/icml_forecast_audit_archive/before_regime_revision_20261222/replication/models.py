"""Construct models only from verified local configuration and weight files."""

import os

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
from inputs import check, paths


def network(size):
    from chronos.chronos_bolt import ChronosBoltModelForForecasting

    check(["bolt" if size == "tiny" else "mini"])
    file = paths()["BOLT_" + size.upper()]
    net = ChronosBoltModelForForecasting.from_pretrained(str(file), local_files_only=True)
    total = sum(p.numel() for p in net.parameters())
    assert total == (8652672 if size == "tiny" else 21236096)
    print(size, total, flush=True)
    return net.to("cuda")


def model():
    from safetensors.torch import load_file
    from tsfm_public import TinyTimeMixerConfig, TinyTimeMixerForPrediction

    check(["ttm"])
    MODEL = paths()["TTM_ROOT"]
    cfg = TinyTimeMixerConfig.from_json_file(str(MODEL / "config.json"))
    assert cfg.context_length == 512 and cfg.prediction_length == 96
    net = TinyTimeMixerForPrediction(cfg).cpu()
    net.load_state_dict(load_file(MODEL / "model.safetensors", device="cpu"), strict=True)
    assert sum(p.numel() for p in net.parameters()) == 805280
    return net
