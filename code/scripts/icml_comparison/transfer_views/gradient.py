"""Gradients in the 16-step transfer comparison. Report only summaries over examples."""

from transfer import (
    OUT,
    np,
    ft,
    torch,
    Engine,
    assigned,
    split,
    order,
    layout,
    trainbank,
    OFF,
    forward,
    prepare,
    save,
)
import time, argparse

EPOCHS = (0, 4, 8, 12)


class Alignment:
    def __init__(self, model, mode):
        self.model = model.eval()
        self.w = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")
        self.params = list(model.parameters())
        self.mode = mode
        self.one = torch.randn(1, 399, device="cuda")
        self.off = torch.tensor([15], device="cuda")
        self.grid = torch.arange(49, device="cuda")
        self.v = torch.ones(49, device="cuda", requires_grad=True)
        for _ in range(3):
            self.measure()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.dot = self.measure()
        self.graph.replay()
        assert self.dot.isfinite().all()
        self.verify()

    def train_grad(self):
        x, y = layout(self.one, self.off, self.mode, 16)
        loss = forward(self.model, "bolt", x, y)
        return torch.autograd.grad(loss, self.params, allow_unused=True)

    def score(self):
        x, _ = layout(self.one.expand(49, -1), self.grid, self.mode, 16)
        q = forward(self.model, "bolt", x)
        k = (self.grid if self.mode == "lead" else self.grid * 0)[:, None] + torch.arange(
            16, device="cuda"
        )
        pred = q.gather(2, k[:, None].expand(-1, 9, -1))
        w = self.w
        q = pred.float().sort(1).values
        return (
            (
                (
                    (q - self.one[:, None, 351:367]).abs()
                    - q * (2 * w.cumsum(0) - 1 - w)[None, :, None]
                )
                * w[None, :, None]
            )
            .sum(1)
            .mean(1)
        )

    def measure(self):
        g = self.train_grad()
        # Differentiate a weighted sum once with respect to the parameters
        # and once with respect to its weights. Gives 49 exact inner products.
        j = torch.autograd.grad(
            self.score(), self.params, grad_outputs=self.v, create_graph=True, allow_unused=True
        )
        v = sum((a * b).sum() for a, b in zip(g, j) if a is not None and b is not None)
        return torch.autograd.grad(v, self.v)[0].detach()

    def verify(self):
        g = self.train_grad()
        for k in (0, 15, 23, 31, 48):
            other = torch.autograd.grad(self.score()[k], self.params, allow_unused=True)
            test = sum((a * b).sum() for a, b in zip(g, other) if a is not None and b is not None)
            torch.testing.assert_close(test, self.dot[k], rtol=3e-4, atol=0.002)

    def __call__(self, rows, offsets):
        self.model.eval()
        out = torch.empty((len(rows), 49), device="cuda")
        for i in range(len(rows)):
            self.one.copy_(rows[i : i + 1])
            self.off.copy_(offsets[i : i + 1])
            self.graph.replay()
            out[i].copy_(self.dot)
        assert out.isfinite().all()
        return out.cpu().numpy()


def run(src):
    prepare()
    dest = OUT / "alignment"
    dest.mkdir(exist_ok=True)
    raw, scale, *_ = ft.ordered(src)
    x = torch.tensor(raw.reshape(-1, 399), dtype=torch.float32, device="cuda")
    sc = scale.repeat(2)
    eng = Engine("bolt")
    for mode in ("lead", "clock", "aligned"):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            grad = Alignment(eng.model, mode)
        for r in range(4):
            times = assigned(len(x), r)
            for i in range(5):
                p = dest / f"{src}_{mode}_{r}_{i}.npz"
                if p.exists():
                    continue
                t = time.monotonic()
                train, _, _, seed = split(len(x), r, i)
                ids = order(train, seed)
                bank = trainbank(x, ids, times[ids], mode, 16).view(16, -1, 128, 415)
                rng = np.random.default_rng([31572, r, i])
                idx = np.concatenate(
                    [
                        rng.choice(np.flatnonzero(train & (times == a)), 4, replace=False)
                        for a in OFF
                    ]
                )
                eng.reset(seed)
                values = []
                for ep in EPOCHS:
                    inner = grad(x[idx], torch.as_tensor(times[idx], device="cuda"))
                    if ep == 0 and r == 0 and i == 0:
                        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                            grad.verify()
                    values.append((inner * 100 / sc[idx, None]).reshape(len(OFF), 4, 49).mean(1))
                    eng.train(bank[ep : ep + 4].flatten(0, 1), seed, reset=False)
                cr = eng.score(x, sc, np.arange(49), mode, 16)
                with np.load(OUT / "folds" / f"{src}_bolt_{mode}_{r}_{i}.npz") as f:
                    np.testing.assert_allclose(cr, f["cr"], atol=1.0e-5, rtol=1.0e-5)
                save(p, dot=np.stack(values), epochs=EPOCHS, assigned=OFF)
                print(
                    p.stem,
                    round(time.monotonic() - t, 1),
                    round(torch.cuda.max_memory_reserved() / 1e9, 1),
                    flush=True,
                )
        del grad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    run(["sense", "uci"][ap.parse_args().part])
