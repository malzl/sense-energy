"""Chronos-Bolt Tiny fits of study O without a GPU, for the datasets that the GPU queue did not reach.

    CUDA_VISIBLE_DEVICES= python -Bu keep.py keep/bolt_cpu.py <dataset> --base
    CUDA_VISIBLE_DEVICES= python -Bu keep.py keep/bolt_cpu.py <dataset> --rep R [--fold I]

Data, split, order of batches, seeds, optimiser, training step and checkpoint rule are those of domains/bolt.py, whose
functions are used wherever they do not need a GPU. Three things differ from the first run, so these are new fits and
not copies of the stored ones: dropout draws its random numbers from the CPU generator, forecasts are computed in
32-bit floats (the first run used bfloat16 on the GPU), and no CUDA graph is recorded. The comparison of domains/bolt.py
with an earlier study (tolerance 2e-5) is therefore left out. keep.py prints and stores how far every fit is from the
first run. `--base` scores the pretrained model once per dataset; the fits read that file, so that several processes
can work on one dataset.
"""

import argparse
import hashlib
import os
import time
from pathlib import Path
from types import SimpleNamespace

import bolt
import numpy as np
import torch
from panels import DAILY, OUT, fit, prepare, tr


def network():
    """The pretrained model from the files of the first run, kept on the CPU."""
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    from exposure import DIGEST

    folder = Path(os.environ.get("BOLT_TINY", "/tmp/sense-icml27-bolt"))
    for name, value in DIGEST.items():
        with (folder / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == value
    net = ChronosBoltModelForForecasting.from_pretrained(str(folder), local_files_only=True)
    assert sum(p.numel() for p in net.parameters()) == 8652672
    return net


class Engine(tr.Engine):
    """The engine of domains/bolt.py with plain calls in the place of recorded graphs. `reset` and `score` are inherited."""

    step = bolt.Engine.step

    def __init__(self, daily):
        self.name, self.daily, self.length = "bolt", daily, 63 if daily else 351
        torch.manual_seed(878210)
        self.model = network()
        self.initial = {k: t.clone() for k, t in self.model.state_dict().items()}
        self.params = list(self.model.parameters())
        self.rate = 1e-5
        self.opt = torch.optim.AdamW(self.params, lr=self.rate, weight_decay=0)
        self.batch = torch.zeros(tr.B, 415)
        self.eval_x = torch.zeros(512, 351)
        self.graph = SimpleNamespace(replay=self.fit_step)
        self.ev = SimpleNamespace(replay=self.forecast)

    def fit_step(self):
        self.loss = self.step()

    def forecast(self):
        self.q = self.predict()

    def predict(self):
        return tr.forward(self.model, "bolt", self.eval_x[:, -self.length :])


def on_cpu(src):
    (x, sc, *_), (z, j, sz, *_) = prepare(src)
    return (
        torch.as_tensor(x.reshape(-1, x.shape[-1])),
        sc.repeat(2),
        torch.as_tensor(z.reshape(-1, z.shape[-1])[: len(j)]),
        sz,
    )


def run(eng, src, rep, folds, base_only):
    x, sc, z, scz = on_cpu(src)
    daily = src in DAILY
    gap, h = (7, 7) if daily else (15, 48)
    xscore, zscore = bolt.padded(x, daily), bolt.padded(z, daily)

    def score(y, denom):
        return eng.score(y, denom, [gap, 0], "lead", h)

    path = OUT / f"bolt-{src}-base.npz"
    if base_only:
        if not path.exists():
            t = time.monotonic()
            eng.reset(1)
            base = score(xscore, sc)
            tr.save(path, cr=base, future=score(zscore, scz))
            print(path.name, round(time.monotonic() - t, 2), time.strftime("%H:%M:%S"), flush=True)
        return
    with np.load(path) as old:
        base, later = old["cr"], old["future"]
    for i in folds:
        train, val, test, seed = tr.split(len(x), rep, i)
        for arm in fit.ARMS:
            path = OUT / f"bolt-{src}-{rep}-{i}-{arm}.npz"
            if path.exists():
                continue
            t = time.monotonic()
            bank = bolt.batches(x, train, seed, arm, gap, h).reshape(16, -1, 128, 415)
            scores, loss, best, state = [base], [], 0, eng.initial
            eng.reset(seed)
            for ep, steps in enumerate(bank, 1):
                eng.model.train()
                for row in steps:
                    eng.batch.copy_(row)
                    eng.graph.replay()
                    loss.append(eng.loss.detach().clone())
                if ep in fit.EPOCHS:
                    scores.append(score(xscore, sc))
                    if scores[-1][val].mean() < scores[best][val].mean():
                        best = len(scores) - 1
                        state = {k: v.clone() for k, v in eng.model.state_dict().items()}
            trace = torch.stack(loss).numpy()
            assert np.isfinite(trace).all()
            assert all(a["step"].item() == len(loss) for a in eng.opt.state.values())
            eng.model.load_state_dict(state)
            np.testing.assert_allclose(score(xscore, sc), scores[best], rtol=1.0e-6)
            future = score(zscore, scz) if best else later
            tr.save(
                path,
                cr=np.stack(scores),
                best=best,
                epochs=fit.EPOCHS,
                future=future,
                train=train,
                val=val,
                test=test,
                seed=seed,
                loss=trace,
                device="cpu",
            )
            print(
                path.name,
                "epoch",
                fit.EPOCHS[best],
                round(time.monotonic() - t, 2),
                time.strftime("%H:%M:%S"),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--rep", type=int, choices=range(4))
    ap.add_argument("--fold", type=int, choices=range(5))
    a = ap.parse_args()
    assert a.base != (a.rep is not None) and not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_float32_matmul_precision("highest")
    run(
        Engine(a.dataset in DAILY),
        a.dataset,
        a.rep,
        range(5) if a.fold is None else [a.fold],
        a.base,
    )
