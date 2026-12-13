"""Forecast native and donor-steered distributions, selecting all scalars on earlier dates."""

import json
import sys
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from attention_cases import LENGTH, OUT, QS
from attention_operator import TemporalIntervention

BETA = [0.0, np.log(2), -np.log(2), np.log(4), -np.log(4)]
BLEND = [0.0, 0.1, 0.25, 0.5, 1.0]
LEVELS = [round(v, 1) for v in QS]


def load(family):
    if family == "chronos2":
        from chronos import BaseChronosPipeline

        return BaseChronosPipeline.from_pretrained(
            "amazon/chronos-2",
            revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
            device_map="cuda",
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
        )
    from fm_worker import load_new_model

    return load_new_model(family)


def predict(model, family, x, h):
    x = torch.as_tensor(x, device="cuda")
    if family == "timestral":
        y = model.forecast(x, prediction_length=h)
        q = torch.stack([y.quantile(v)[:, 0] for v in LEVELS], dim=-1)
    elif family == "t0gamma":
        q = model.predict(x, horizon=h, quantile_levels=LEVELS).quantiles
    else:
        # Direct forward preserves row order for per-row patch masks.
        m = model.model
        result = m(
            context=x,
            group_ids=torch.arange(len(x), device=x.device),
            num_output_patches=(h + m.chronos_config.output_patch_size - 1)
            // m.chronos_config.output_patch_size,
        )
        idx = [
            min(range(len(m.quantiles)), key=lambda i: abs(float(m.quantiles[i]) - v))
            for v in LEVELS
        ]
        if max(abs(float(m.quantiles[i]) - v) for i, v in zip(idx, LEVELS, strict=True)) > 1.0e-5:
            raise ValueError("Quantile grid mismatch")
        q = result.quantile_preds[:, idx, :h].transpose(1, 2)
    if q.shape != (len(x), h, len(QS)) or not torch.isfinite(q).all():
        raise ValueError(f"Invalid quantiles from {family}")
    return q.float().cpu().numpy()


def score(q, y, scale):
    err = (y[:, :, None] - q) / scale[:, None, None]
    return np.maximum(QS * err, (QS - 1) * err).mean(axis=(1, 2))


def summary(loss, meta):
    return pd.DataFrame(dict(day=meta.day, loss=loss)).groupby("day").loss.mean().mean()


@torch.inference_mode()
def run(m):
    frame = pd.read_parquet(OUT / "cases.parquet")
    with np.load(OUT / "cases.npz") as f:
        x, y, good, wrong, weekly, gap = [
            f[k] for k in ("x", "y", "good", "wrong", "weekly", "gap")
        ]
    model = load(m)
    op = TemporalIntervention(m, model)
    quantile_times = {}
    dev = np.flatnonzero(frame.split.eq("dev"))
    test = np.flatnonzero(frame.split.eq("test"))
    h = int(gap.max() + 48)

    def calculate(ids, starts=good, beta=None, mode="bias", audit=False):
        if len(set(gap[ids])) != 1:
            raise ValueError("Expected fixed target offset")
        chunks = []
        t = perf_counter()
        for group in np.array_split(ids, max(1, int(np.ceil(len(ids) / 32)))):
            ctx = (
                op.apply(starts[group], LENGTH, beta, mode, audit)
                if beta is not None
                else nullcontext()
            )
            with ctx:
                chunks.append(predict(model, m, x[group], h)[:, gap[group[0]] : gap[group[0]] + 48])
        q = np.concatenate(chunks)
        quantile_times[f"{len(ids)} {mode} {beta}"] = round(perf_counter() - t, 4)
        return q

    sample = dev[:8]
    raw = calculate(sample)
    if m == "chronos2":
        native, _ = model.predict_quantiles(
            torch.as_tensor(x[sample])[:, None, :],
            prediction_length=h,
            quantile_levels=LEVELS,
            batch_size=len(sample),
        )
        native = torch.stack(native)[:, 0, gap[sample[0]] : h].cpu().numpy()
        np.testing.assert_allclose(native, raw, rtol=0.001, atol=0.001)
    zero = calculate(sample, beta=0.0)
    const = calculate(sample, beta=np.log(2), mode="constant")
    fixed = calculate(sample, beta=np.log(2), audit=True)
    scale = frame.scale.to_numpy()
    invariant = float(np.max(abs(const - raw) / scale[sample, None, None]))
    if not np.array_equal(zero, raw) or invariant > 1.0e-4:
        raise ValueError(f"Identity check failed: {invariant}, {abs(zero - raw).max()}")
    diagnostic = dict(
        layer=op.path,
        patch_size=op.ps,
        zero_max=float(abs(zero - raw).max()),
        constant_max_relative=invariant,
        steered_max_relative=float(np.max(abs(fixed - raw) / scale[sample, None, None])),
        head_identity=op.diagnostics,
    )
    (OUT / f"{m}_operator.json").write_text(json.dumps(diagnostic, indent=2) + "\n")

    def donor(ids, starts):
        return x[ids[:, None], starts[ids, None] + np.arange(48)]

    def shift(q, history, weight):
        return q + weight * (history - q[:, :, 4])[:, :, None]

    base = calculate(dev)
    dev_loss = {}
    for b in BETA:
        q = base if not b else calculate(dev, beta=b)
        dev_loss[b] = summary(score(q, y[dev], scale[dev]), frame.iloc[dev])
    w_loss = {
        w: summary(score(shift(base, donor(dev, good), w), y[dev], scale[dev]), frame.iloc[dev])
        for w in BLEND
    }
    beta = float(min(dev_loss, key=dev_loss.get))
    weight = float(min(w_loss, key=w_loss.get))
    selection = dict(
        beta=beta,
        weight=weight,
        beta_development={str(k): v for k, v in dev_loss.items()},
        external_development={str(k): v for k, v in w_loss.items()},
    )
    (OUT / f"{m}_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(m, beta, weight, flush=True)
    base = calculate(test)
    fixed = calculate(test, beta=np.log(2))
    outputs = {
        "native": base,
        "fixed_double_odds": fixed,
        "biased": base
        if beta == 0
        else (fixed if beta == np.log(2) else calculate(test, beta=beta)),
        "wrong_fixed": calculate(test, wrong, np.log(2)),
        "external": shift(base, donor(test, good), weight),
        "wrong_external": shift(base, donor(test, wrong), weight),
        "seasonal_analogue": shift(base, donor(test, good), 1.0),
        "weekly": shift(base, donor(test, weekly), 1.0),
        "top_half_heads": calculate(test, beta=0.0, mode="top"),
        "random_half_heads": calculate(test, beta=0.0, mode="random"),
    }
    outputs["wrong_biased"] = (
        base
        if beta == 0
        else outputs["wrong_fixed"]
        if beta == np.log(2)
        else calculate(test, wrong, beta)
    )
    outputs["wrong_top_half_heads"] = calculate(test, wrong, 0.0, mode="top")
    rows = []
    for arm, q in outputs.items():
        loss = score(q, y[test], scale[test])
        sel = frame.iloc[test].copy()
        sel["arm"] = arm
        sel["pinball_pct"] = 100 * loss
        sel["mae_pct"] = 100 * np.mean(abs(q[:, :, 4] - y[test]), axis=1) / scale[test]
        sel["peak_error_pct"] = (
            100 * abs(q[:, :, 4].max(axis=1) - y[test].max(axis=1)) / scale[test]
        )
        sel["peak_timing_hours"] = 0.5 * np.abs(q[:, :, 4].argmax(axis=1) - y[test].argmax(axis=1))
        sel["coverage_pct"] = 100 * ((q[:, :, 0] <= y[test]) & (y[test] <= q[:, :, -1])).mean(
            axis=1
        )
        sel["width_pct"] = 100 * (q[:, :, -1] - q[:, :, 0]).mean(axis=1) / scale[test]
        sel["upper_pinball_pct"] = (
            100
            * np.maximum(0.9 * (y[test] - q[:, :, -1]), -0.1 * (y[test] - q[:, :, -1])).mean(axis=1)
            / scale[test]
        )
        sel["quantile_move_pct"] = 100 * np.abs(q - base).mean(axis=(1, 2)) / scale[test]
        rows.append(sel)
    target = OUT / f"{m}_scores.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(target.with_suffix(".partial"), index=False)
    target.with_suffix(".partial").replace(target)
    (OUT / f"{m}_timings.json").write_text(json.dumps(quantile_times, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
