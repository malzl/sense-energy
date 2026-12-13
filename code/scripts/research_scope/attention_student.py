"""Fit equal-budget head-output gains with and without restricted-view teacher losses."""

import json
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from attention_cases import LENGTH, OUT
from attention_forecast import load, predict, score
from attention_operator import TemporalIntervention

OBJECTIVES = ("forecast_only", "two_view", "ungated_distillation")


class CachedTail:
    """Replay only the unchanged-input suffix. Every new batch captures its own trunk state."""

    def __init__(self, family, model, op, x, h):
        self.model, self.family, self.op, self.x, self.h = model, family, op, x, h
        if family == "chronos2":
            self.parent, self.attr = model.model.encoder, "block"
        else:
            self.parent = (model.model if family == "timestral" else model).transformer
            self.attr = "layers"
        self.blocks = getattr(self.parent, self.attr)
        self.start = next(i for i, block in enumerate(self.blocks) if op.module in block.modules())
        self.inputs = []

        def capture(_mod, inputs):
            self.inputs.append(inputs[0].detach())

        handle = self.blocks[self.start].register_forward_pre_hook(capture)
        try:
            self.native = predict(model, family, x, h)
        finally:
            handle.remove()

    @contextmanager
    def replay(self):
        count = 0

        def restore(_mod, args):
            nonlocal count
            x = self.inputs[count]
            count += 1
            return (x, *args[1:])

        setattr(self.parent, self.attr, self.blocks[self.start :])
        handle = self.blocks[self.start].register_forward_pre_hook(restore)
        try:
            yield
            if count != len(self.inputs):
                raise ValueError("Incomplete tail replay")
        finally:
            handle.remove()
            setattr(self.parent, self.attr, self.blocks)

    def forward(self, starts, mode, theta):
        weights = torch.as_tensor(1 + 0.5 * np.tanh(theta), dtype=torch.float32)
        with self.replay(), self.op.apply(starts, LENGTH, 0.0, mode, head_weights=weights):
            return predict(self.model, self.family, self.x, self.h)


def huber(residual):
    return np.where(
        np.abs(residual) < 0.25, 0.5 * residual**2, 0.25 * (abs(residual) - 0.125)
    ).mean()


def student_loss(w, objective, cache, r, g, target, scale, teacher_in, teacher_out):
    full = cache.forward(r, "learned", w)[:, g:]
    inside = cache.forward(r, "top", w)[:, g:]
    val = score(full, target, scale).mean() + score(inside, target, scale).mean()
    if objective != "forecast_only":
        qin = inside if objective == "two_view" else full
        qout = cache.forward(r, "outside", w)[:, g:] if objective == "two_view" else full
        val += huber((qin - teacher_in) / scale[:, None, None]) + huber(
            (qout - teacher_out) / scale[:, None, None]
        )
    return val


@torch.inference_mode()
def run(family):
    model = load(family)
    op = TemporalIntervention(family, model)
    heads = getattr(op.module, "num_heads", None) or op.module.n_heads
    df = pd.read_parquet(OUT / "cases.parquet")
    with np.load(OUT / "cases.npz") as f:
        x, y, starts, wrong, gaps = [f[k] for k in ("x", "y", "good", "wrong", "gap")]
    h = int(gaps.max() + 48)
    g = int(gaps.min())
    if g + 48 != h:
        raise ValueError("Expected fixed issue time")
    train = np.flatnonzero(df.split.eq("train"))
    test = np.flatnonzero(df.split.eq("test"))
    rng = np.random.default_rng(32713)
    # Every objective receives the same 1,585 cases, order, perturbation directions and updates.
    arms = {s: np.zeros(heads) for s in OBJECTIVES}
    moments = {s: np.zeros(heads) for s in OBJECTIVES}
    second = {s: np.zeros(heads) for s in OBJECTIVES}
    separation = []
    for step, ids in enumerate(
        np.array_split(rng.permutation(train), int(np.ceil(len(train) / 24))), 1
    ):
        a = x[ids]
        r = starts[ids]
        scale = df.scale.to_numpy()[ids]
        region = (np.arange(LENGTH)[None, :] >= r[:, None]) & (
            np.arange(LENGTH)[None, :] < r[:, None] + 48
        )
        teacher_in = predict(model, family, np.where(region, a, np.nan), h)[:, g:]
        teacher_out = predict(model, family, np.where(~region, a, np.nan), h)[:, g:]
        separation.extend((abs(teacher_in - teacher_out).mean(axis=(1, 2)) / scale).tolist())
        cache = CachedTail(family, model, op, a, h)
        if step == 1:
            chk = cache.forward(r, "learned", np.zeros(heads))
            np.testing.assert_allclose(cache.native, chk, rtol=1.0e-5, atol=1.0e-5)
        sign = rng.choice([-1.0, 1.0], heads)
        for objective, theta in arms.items():
            # Same central finite differences at the exact native model outputs;
            # these support both non-differentiable published inference wrappers.
            eps = 0.08
            args = (objective, cache, r, g, y[ids], scale, teacher_in, teacher_out)
            plus = student_loss(theta + eps * sign, *args)
            minus = student_loss(theta - eps * sign, *args)
            grad = (plus - minus) / (2 * eps) * sign
            moments[objective] = 0.9 * moments[objective] + 0.1 * grad
            second[objective] = 0.999 * second[objective] + 0.001 * grad * grad
            theta -= (
                0.04
                * (moments[objective] / (1 - 0.9**step))
                / (np.sqrt(second[objective] / (1 - 0.999**step)) + 1.0e-8)
            )
        if step % 10 == 0:
            print(family, step, flush=True)
    separation = np.asarray(separation)
    weights = {
        "layer": op.path,
        "parameters_per_student": heads,
        "optimizer": "paired SPSA gradient, Adam, one epoch, fixed learning rate .04",
        "train_cases": int(len(train)),
        "mean_teacher_gap_pct": float(100 * separation.mean()),
        "teacher_gap_above_1pct_fraction": float((separation > 0.01).mean()),
        "log_gain_parameters": {s: w.tolist() for s, w in arms.items()},
    }
    (OUT / f"{family}_students.json").write_text(json.dumps(weights, indent=2) + "\n")
    rows = []
    for ids in np.array_split(test, int(np.ceil(len(test) / 32))):
        cache = CachedTail(family, model, op, x[ids], h)
        scale = df.scale.to_numpy()[ids]
        ref = cache.native[:, g:]
        for objective, w in arms.items():
            for name, mode, regions in (
                ("ordinary", "learned", starts),
                ("prompted", "top", starts),
                ("wrong", "top", wrong),
                ("random", "random", starts),
            ):
                q = cache.forward(regions[ids], mode, w)[:, g:]
                rec = df.iloc[ids].copy()
                rec["arm"] = objective + "_" + name
                rec["pinball_pct"] = 100 * score(q, y[ids], scale)
                rec["mae_pct"] = 100 * abs(q[:, :, 4] - y[ids]).mean(axis=1) / scale
                rec["coverage_pct"] = 100 * ((q[:, :, 0] <= y[ids]) & (y[ids] <= q[:, :, -1])).mean(
                    axis=1
                )
                rec["width_pct"] = 100 * (q[:, :, -1] - q[:, :, 0]).mean(axis=1) / scale
                rec["upper_pinball_pct"] = (
                    100
                    * np.maximum(0.9 * (y[ids] - q[:, :, -1]), -0.1 * (y[ids] - q[:, :, -1])).mean(
                        axis=1
                    )
                    / scale
                )
                rec["quantile_move_pct"] = 100 * abs(q - ref).mean(axis=(1, 2)) / scale
                rows.append(rec)
    dst = OUT / f"{family}_student_scores.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(dst.with_suffix(".partial"), index=False)
    dst.with_suffix(".partial").replace(dst)


if __name__ == "__main__":
    run(sys.argv[1])
