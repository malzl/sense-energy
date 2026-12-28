"""KDD 30-minute targets under four repetition factors and original fine history.

Run with the Chronos 3 environment and the cached Timestral source. The direct
Chronos model calls in forecast.runbatch bypass automatic short-history
upsampling and use singleton groups. Timestral receives univariate batch rows.
"""

import gc
import os
import sys
import time
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
import numpy as np
import pandas as pd
import torch
from common import OUT
from forecast_released import make_model
from kdd import load, prepare

sys.path.append(str(Path(__file__).resolve().parents[1]))
from coupling import measures

DEST = OUT.parent / "coupling"
MODELS = ["chronos3-base", "chronos2", "timestral-209m"]
METRICS = ["lower", "score", "upper", "mean_error", "median_error"]


def evaluate(predict, x, r, mask, target, batch=32):
    results = []
    for start in range(0, len(x), batch):
        i = slice(start, start + batch)
        q = predict(x[i], 96 * r).astype(float).reshape(-1, 96, r, 9)
        assert q.shape[0] == len(x[i]) and np.isfinite(q).all()
        raw_crossings = (np.diff(q, axis=-1) < 0).any(-1).sum(-1)
        z = measures(q, target[i])
        if r == 1:  # no dependence uncertainty
            z[..., 0] = z[..., 2] = z[..., 1]
        # Point forecasts use the reported 0.5 quantile as in the TimesFM
        # comparison. Only the distributional scores rearrange crossed deciles.
        mae = np.abs(q[..., 4].mean(-1) - target[i])
        values = np.concatenate([z, mae[..., None], raw_crossings[..., None]], axis=-1)
        assert np.isfinite(values[mask[i]]).all()
        results.append(np.where(mask[i, :, None], values, 0).sum(axis=1))
    return np.concatenate(results)


def summarize(per_case, idx, n):
    subset = per_case[idx]
    win = subset.groupby("window")[METRICS + ["crossings", "targets"]].sum()
    assert len(win) == 10 and win.targets.sum() == {134: 127933, 16: 15272}[n]
    assert subset.site.nunique() == n
    win[METRICS] = win[METRICS].div(win.targets, axis=0)
    return win.reset_index().assign(turbines=n)


def compare(frame):
    weights = np.random.default_rng(10863).exponential(size=(9999, 5)).repeat(2, 1)
    rows = []
    for (model, n), d in frame.groupby(["model", "turbines"], sort=False):
        direct = d[d.arm == "direct"].set_index("window")
        base = direct.score * direct.targets
        for arm, part in d.groupby("arm", sort=False):
            part = part.set_index("window")
            np.testing.assert_array_equal(part.targets, direct.targets)
            obs = part.score * part.targets
            means = part[METRICS].mul(part.targets, axis=0).sum() / part.targets.sum()
            delta = 100 * (1 - obs.sum() / base.sum())
            low, high = np.quantile(100 * (1 - (weights @ obs) / (weights @ base)), [.025, .975])
            rows.append(dict(
                model=model, turbines=n, arm=arm, factor=part.factor.iloc[0],
                targets=part.targets.sum(), **means.to_dict(), crossings=int(part.crossings.sum()),
                gain=delta, gain_lo=low, gain_hi=high, wins=int((obs < base).sum()),
            ))
    return pd.DataFrame(rows)


@torch.inference_mode()
def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        8 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.manual_seed(729)
    data = prepare(load(), 134)
    old, target, _, _, sites, windows = data["30T", "native"]
    fine, t, _, _, s, w = data["10T", "native"]
    assert np.array_equal(sites, s) and np.array_equal(windows, w)
    assert fine.shape == (1340, 2304) and old.shape == (1340, 768)
    mask = np.isfinite(t.reshape(len(s), 96, 3)).all(-1)
    np.testing.assert_allclose(t.reshape(len(s), 96, 3).mean(-1)[mask], target[mask], atol=.00013)
    pilot = np.isin(sites, np.random.default_rng(411172).permutation(134)[:16])
    assert mask.sum() == 127933 and mask[pilot].sum() == 15272
    DEST.mkdir(parents=True, exist_ok=True)
    frames = []
    for model in MODELS:
        start = time.monotonic()
        predict = make_model(model)
        for arm, r in [("direct", 1), ("repeat2", 2), ("repeat3", 3), ("repeat4", 4), ("original", 3)]:
            x = fine if arm == "original" else np.repeat(old, r, axis=1)
            agg = evaluate(predict, x.astype("f"), r, mask, target)
            results = pd.DataFrame(agg, columns=METRICS + ["crossings"]).assign(
                site=sites, window=windows, targets=mask.sum(-1)
            )
            for idx, n in [(np.ones(len(sites), bool), 134), (pilot, 16)]:
                frames.append(summarize(results, idx, n).assign(model=model, arm=arm, factor=r))
            table = pd.concat(frames, ignore_index=True)
            report = compare(table)
            table.to_csv(DEST / "wind_models_windows.csv", index=False)
            report.to_csv(DEST / "wind_models.csv", index=False)
            print(model, arm, f"{time.monotonic() - start:.1f} s",
                  round(torch.cuda.max_memory_reserved() / 2**20), "MiB", flush=True)
            current = report[(report.model == model) & (report.arm == arm)]
            print(current.round(3).to_string(index=False), flush=True)
        del predict
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    run()
