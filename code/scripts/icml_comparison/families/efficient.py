"""Optional memory-limited TimesFM worker. The unmodified fit.py is sufficient.

Recompute activations for backward to fit beside other GPU work. Validate
one full training path, checkpoint selection and all scores against the
already completed first fold before starting any additional folds.
"""

import argparse
import torch
import numpy as np
from torch.utils.checkpoint import checkpoint
import fit


def rematerialise(layer):
    original = layer.forward

    def forward(h, *args):
        if not torch.is_grad_enabled():
            return original(h, *args)
        # No dropout is used in this released model.
        return checkpoint(original, h, *args, use_reentrant=False, preserve_rng_state=False)

    layer.forward = forward


class Small(fit.Engine):
    def __init__(self, name):
        assert name == "t3"
        torch.cuda.set_per_process_memory_fraction(0.29)
        super().__init__(name)

    def step(self):
        if not getattr(self, "patched", False):
            for layer in self.m.net.transformer_stack.layers:
                rematerialise(layer)
            self.patched = True
        return super().step()


def replay(engine, src="uci"):
    # One deterministic verification fit. Its results are discarded.
    x, sc, z, scz = fit.tr.data(src)
    tr, va, _, seed = fit.tr.split(len(x), 0, 0)
    engine.reset(seed)
    scores = [engine.score(x, sc)]
    batches = fit.bank(x, tr, seed, "fixed").reshape(16, -1, 128, 402)
    state = engine.initial
    best = 0
    losses = []
    for ep, bs in enumerate(batches, 1):
        engine.m.net.train()
        for b in bs:
            engine.batch.copy_(b)
            engine.graph.replay()
            losses.append(engine.loss.detach().clone())
        if ep in fit.EPOCHS:
            scores.append(engine.score(x, sc))
            if scores[-1][va].mean() < scores[best][va].mean():
                best = len(scores) - 1
                state = engine.snapshot()
    with np.load(fit.OUT / "t3-uci-0-0-fixed.npz") as f:
        assert int(f["best"]) == best
        np.testing.assert_array_equal(f["loss"], torch.stack(losses).cpu().numpy())
        np.testing.assert_array_equal(f["cr"], np.stack(scores))
        engine.m.net.load_state_dict(state)
        np.testing.assert_array_equal(f["future"], engine.score(z, scz))
    print("All verification fold losses, checkpoints and later scores identical.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[4, 3, 2, 1, 0])
    args = ap.parse_args()
    fit.prepare()
    engine = Small("t3")
    replay(engine)
    fit.Engine = lambda _: engine
    fit.prepare = lambda _: None
    fit.run("t3", ["uci"], args.reps, args.folds)
