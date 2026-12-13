"""Controlled donor, permuted-marker, unrelated future and reversed-regime experiments."""

import sys

import numpy as np
import pandas as pd
import torch
from attention_cases import LENGTH, OUT
from attention_forecast import load, predict, score
from attention_operator import TemporalIntervention


@torch.inference_mode()
def run(family):
    rng = np.random.default_rng(913448)
    rows = []
    model = load(family)
    op = TemporalIntervention(family, model)
    for sample in range(8):
        b = 32
        h = 63
        t = np.arange(LENGTH)
        x = (100 + 6 * np.sin(2 * np.pi * t / 48)[None, :] + rng.normal(0, 3, (b, LENGTH))).astype(
            "float32"
        )
        # Same prefix on the two candidates; the supplied marker chooses the donor.
        which = rng.integers(0, 2, b)
        ids = np.arange(b)
        phase = np.linspace(0, 3 * np.pi, 48)
        amp = rng.uniform(14, 25, b)
        pattern = amp[:, None] * (1 + 0.6 * np.sin(phase))
        donor = np.stack([100 - pattern, 100 + pattern], axis=1).astype("float32")
        candidates = np.array([672, 1344])
        for j, start in enumerate(candidates):
            x[:, start - 48 : start] = 100
            x[:, start : start + 48] = donor[:, j, :]
        x[:, -1] = np.where(which, 105, 95)  # issuance-time observed marker
        err = rng.normal(0, 2, (b, 48))
        base = predict(model, family, x, h)[:, -48:]
        norm = np.full(b, 100.0)
        sel = donor[ids, which]
        alt = donor[ids, 1 - which]
        with op.apply(candidates[which], LENGTH, np.log(2)):
            good = predict(model, family, x, h)[:, -48:]
        with op.apply(candidates[1 - which], LENGTH, np.log(2)):
            bad = predict(model, family, x, h)[:, -48:]
        for regime, y in (
            ("marked", sel + err),
            ("permuted", donor[ids, rng.permutation(which)] + err),
            ("independent", 100 + err),
            ("reversed", alt + err),
        ):
            for name, q in (
                ("native", base),
                ("internal", good),
                ("wrong_internal", bad),
                ("external_marked", base + (sel - base[:, :, 4])[:, :, None]),
                ("external_wrong", base + (alt - base[:, :, 4])[:, :, None]),
            ):
                move = np.mean(q[:, :, 4] - base[:, :, 4], axis=1)
                signed = np.where(which, 1.0, -1.0) * move
                for i, val in enumerate(score(q, y, norm)):
                    rows.append(
                        dict(
                            seed=913448,
                            example=sample * b + i,
                            regime=regime,
                            arm=name,
                            pinball_pct=val * 100,
                            mae=np.abs(q[i, :, 4] - y[i]).mean(),
                            signed_movement=signed[i],
                            coverage_pct=100
                            * np.mean((q[i, :, 0] <= y[i]) & (y[i] <= q[i, :, -1])),
                        )
                    )
    s = pd.DataFrame(rows)
    s.groupby(["regime", "arm"])[
        ["pinball_pct", "mae", "signed_movement", "coverage_pct"]
    ].mean().reset_index().to_csv(OUT / f"{family}_synthetic.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
