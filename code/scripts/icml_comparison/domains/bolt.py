"""The earlier Bolt exposure experiment with a validation choice and a separate later period."""

import sys
import time
from panels import tr, fit, OUT, DAILY, SOURCES, on_gpu
from target_counts import origins
import numpy as np
import torch


class Engine(tr.Engine):
    # The daily histories need only two input patches.
    def __init__(self, daily):
        self.daily = daily
        self.length = 63 if daily else 351
        super().__init__("bolt", bs=512)

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        loss = tr.forward(
            self.model, "bolt", self.batch[:, 351 - self.length : 351], self.batch[:, 351:]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss

    def predict(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return tr.forward(self.model, "bolt", self.eval_x[:, -self.length :])


def batches(x, train, seed, arm, k, h):
    ids = tr.order(train, seed, 64)
    offsets = origins(ids, seed, arm) // 15 * k
    ids = ids[: len(ids) // 4]
    offsets = offsets[: len(ids)]
    if h == 48:
        return tr.trainbank(x, ids, offsets, "lead", 48)
    b = torch.as_tensor(ids, device=x.device)
    offset = torch.as_tensor(offsets, device=x.device)
    grid = torch.arange(-351, 64, device=x.device)
    idx = grid + 63 - offset[..., None]
    tmp = x[b.clip(min=0)].gather(2, idx.clamp(min=0, max=69))
    ok = (idx >= 0) & ((grid < 0) | ((idx >= 63) & (idx < 70) & (b >= 0)[..., None]))
    result = torch.where(ok, tmp, torch.nan)
    assert torch.equal(result[:, :, :351].isfinite().sum(-1), 63 - offset)
    assert torch.equal(result[:, :, 351:].isfinite().sum(-1), 7 * (b >= 0))
    assert torch.equal(
        result[:, :, 351:].masked_select(ok[:, :, 351:]).reshape(-1, 7), x[b[b >= 0], 63:]
    )
    return result


def padded(x, daily):
    if not daily:
        return x
    # tr.score uses a canonical row with target start at column 351.
    return torch.nn.functional.pad(x, (288, 41), value=torch.nan)


def run(eng, src):
    x, sc, z, scz = on_gpu(src)
    daily = src in DAILY
    gap, h = (7, 7) if daily else (15, 48)
    xscore, zscore = padded(x, daily), padded(z, daily)

    def score(y, denom):
        return eng.score(y, denom, [gap, 0], "lead", h)

    eng.reset(1)
    base = score(xscore, sc)
    later = score(zscore, scz)
    path = OUT / f"bolt-{src}-base.npz"
    if not path.exists():
        tr.save(path, cr=base, future=later)
    with np.load(path) as old:
        np.testing.assert_allclose(base, old["cr"], atol=2e-5, rtol=2e-5)
    for r in range(4):
        for i in range(5):
            train, val, test, seed = tr.split(len(x), r, i)
            for arm in fit.ARMS:
                path = OUT / f"bolt-{src}-{r}-{i}-{arm}.npz"
                if path.exists():
                    continue
                t = time.monotonic()
                bank = batches(x, train, seed, arm, gap, h).reshape(16, -1, 128, 415)
                scores = [base]
                eng.reset(seed)
                loss = []
                best = 0
                state = eng.initial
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
                if src in ("sense", "uci"):
                    check = tr.OUT / "paired_times/coverage" / f"{src}_{arm}_{r}_{i}.npz"
                    with np.load(check) as old:
                        np.testing.assert_allclose(
                            np.array(scores)[[1, 3, 5]], old["cr"][:3], atol=2e-5, rtol=2e-5
                        )
                trace = torch.stack(loss).cpu().numpy()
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
                )
                print(
                    path.name,
                    "epoch",
                    fit.EPOCHS[best],
                    round(time.monotonic() - t, 2),
                    time.strftime("%H:%M:%S"),
                )


if __name__ == "__main__":
    tr.prepare()
    torch.cuda.set_per_process_memory_fraction(0.10)
    for daily in [False, True]:
        datasets = [s for s in (sys.argv[1:] or SOURCES) if (s in DAILY) == daily]
        if datasets:
            eng = Engine(daily)
            for src in datasets:
                run(eng, src)
            del eng
            torch.cuda.empty_cache()
