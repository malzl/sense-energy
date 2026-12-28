"""Evaluate the first order approximation on forecast scores for complete days."""

import transfer as tr
from dual import D
from gradient import EPOCHS, Alignment
from transfer import argparse, forward, layout, np, order, prepare, save, split, time, torch


class Daily(Alignment):
    def train_grad(self):
        x, y = layout(self.one, self.off, "lead", 48)
        return torch.autograd.grad(
            forward(self.model, "bolt", x, y), self.params, allow_unused=True
        )

    def score(self):
        # Each offset allows all 48 outcomes in the 64 model outputs.
        offsets = self.grid.remainder(16)
        x, _ = layout(self.one.expand(len(offsets), -1), offsets, "lead", 48)
        q = forward(self.model, "bolt", x)
        k = offsets[:, None] + torch.arange(48, device="cuda")
        pred = q.gather(2, k[:, None].expand(-1, 9, -1)).float().sort(1).values
        w = self.w[None, :, None]
        return (
            (((pred - self.one[:, None, 351:]).abs() - pred * (2 * w.cumsum(1) - 1 - w)) * w)
            .sum(1)
            .mean(1)
        )

    def verify(self):
        g = self.train_grad()
        for k in (0, 1, 7, 14, 15):
            other = torch.autograd.grad(self.score()[k], self.params, allow_unused=True)
            test = sum(
                (a * b).sum()
                for a, b in zip(g, other, strict=True)
                if a is not None and b is not None
            )
            torch.testing.assert_close(test, self.dot[k], rtol=3e-4, atol=0.005)

    def measure(self):
        if self.grid.numel() > 16:
            self.grid = self.grid[:16]
            self.v = self.v[:16].detach().requires_grad_()
        return super().measure()

    def __call__(self, rows):
        self.model.eval()
        out = torch.empty((len(rows), 16), device="cuda")
        for i in range(len(rows)):
            self.one.copy_(rows[i : i + 1])
            self.graph.replay()
            out[i].copy_(self.dot)
        assert out.isfinite().all()
        return out.flip(1).cpu().numpy()


def run(src):
    prepare()
    dest = D / "influence"
    dest.mkdir(exist_ok=True, parents=True)
    raw, scale, *_ = tr.ft.ordered(src)
    x = torch.tensor(raw.reshape(-1, 399), dtype=torch.float32, device="cuda")
    sc = scale.repeat(2)
    eng = tr.Engine("bolt")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        grad = Daily(eng.model, "lead")
    assert grad.off.item() == 15
    for r in range(4):
        for i in range(5):
            p = dest / f"{src}_{r}_{i}.npz"
            if p.exists():
                continue
            now = time.monotonic()
            train, _, _, seed = split(len(x), r, i)
            ids = order(train, seed)
            bank = tr.trainbank(x, ids, np.full_like(ids, 15), "lead", 48).view(16, -1, 128, 415)
            rng = np.random.default_rng([94398, r, i])
            idx = rng.choice(np.flatnonzero(train), 96, replace=False)
            eng.reset(seed)
            values = []
            for ep in EPOCHS:
                inner = grad(x[idx])
                if ep == 0 and r == 0 and i == 0:
                    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                        grad.verify()
                values.append(inner * 100 / sc[idx, None])
                eng.train(bank[ep : ep + 4].flatten(0, 1), seed, reset=False)
            score = eng.score(x, sc, np.arange(15, -1, -1), "lead", 48)
            with np.load(tr.OUT / "folds" / f"{src}_bolt_fixed_{r}_{i}.npz") as f:
                np.testing.assert_allclose(score[:, [0, 15]], f["cr"], atol=2e-5, rtol=2e-5)
            save(p, dot=np.stack(values), idx=idx, cr=score, epochs=EPOCHS)
            print(p.stem, round(time.monotonic() - now, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    run(["sense", "uci"][ap.parse_args().part])
