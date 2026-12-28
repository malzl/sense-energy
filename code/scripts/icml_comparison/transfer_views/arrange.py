"""Within one fit vary input and output positions separately. An aligned fit fixes both."""

import transfer as tr
from dual import D
from transfer import argparse, nn, np, order, prepare, save, split, time, torch, trainbank

NAMES = ["linear", "mlp", "stride8", "bolt", "bolt_high"]
KINDS = ["actual", "mask", "input", "output", "aligned"]
original_build = tr.build
original_forward = tr.forward


def build(name):
    if name == "mlp":
        net = tr.Quantile("linear")
        net.head = nn.Sequential(nn.Linear(352, 256), nn.GELU(), nn.Linear(256, 9 * 64))
        return net.cuda()
    return original_build("bolt" if name == "bolt_high" else name)


def forward(net, name, x, y=None):
    return original_forward(net, "bolt" if name == "bolt_high" else name, x, y)


@torch.no_grad()
def scores(eng, x, sc, aligned):
    eng.model.eval()
    out = torch.empty((len(x), 16, 1 if aligned else 4, 2), device="cuda")
    w = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")
    v = 2 * w.cumsum(0) - 1 - w
    for start in range(0, len(x), len(eng.eval_x)):
        part = x[start : start + len(eng.eval_x)]
        buf = eng.eval_x[: len(part)]
        y = part[:, None, 351:]
        values = out[start : start + len(part)]

        def loss(q, y=y):
            q = q.float().sort(1).values
            err = (((q - y).abs() - q * v[None, :, None]) * w[None, :, None]).sum(1)
            return torch.stack([err.mean(1), err[:, 15:].mean(1)], axis=1)

        for k in range(16):
            p = 336 + k
            if aligned:
                buf[:, :p].copy_(part[:, :p])
                buf[:, p:] = torch.nan
                eng.ev.replay()
                values[:, k, 0].copy_(loss(eng.q[: len(part), :, :48]))
            else:
                q = 15 - k
                buf[:, :q] = torch.nan
                buf[:, q:].copy_(part[:, :p])
                eng.ev.replay()
                if k == 0:
                    early = eng.q[: len(part)].clone()
                values[:, k, 0].copy_(loss(eng.q[: len(part), :, q : q + 48]))
                values[:, k, 3].copy_(loss(early[:, :, q : q + 48]))
                buf[:, 351 - k :] = torch.nan
                eng.ev.replay()
                values[:, k, 1].copy_(loss(eng.q[: len(part), :, q : q + 48]))
                values[:, k, 2].copy_(loss(eng.q[: len(part), :, 15:63]))
    assert out.isfinite().all()
    if not aligned:
        assert torch.equal(out[:, 0], out[:, 0, :1].expand(-1, 4, 2))
    return (out.cpu().numpy().astype(float) * 100 / sc[:, None, None, None]).astype("f")


def run(src, names):
    prepare()
    tr.build = build
    tr.forward = forward
    directory = D / "arrange"
    directory.mkdir(exist_ok=True, parents=True)
    x, sc, *_ = tr.data(src)
    for name in names:
        eng = tr.Engine(name)
        for r in range(4):
            for i in range(5):
                p = directory / f"{src}_{name}_{r}_{i}.npz"
                if p.exists():
                    continue
                now = time.monotonic()
                a, b, c, seed = split(len(x), r, i)
                ids = order(a, seed)
                cr = []
                for mode in ["lead", "aligned"]:
                    eng.train(trainbank(x, ids, np.full_like(ids, 15), mode, 48), seed)
                    value = scores(eng, x, sc, mode == "aligned")
                    if name == "bolt" and mode == "lead":
                        with np.load(tr.OUT / "folds" / f"{src}_bolt_fixed_{r}_{i}.npz") as prev:
                            np.testing.assert_allclose(
                                value[:, [0, 15], 0, 0], prev["cr"], atol=2.0e-5, rtol=2.0e-5
                            )
                    cr.append(value)
                save(p, cr=np.concatenate(cr, axis=2), train=a, test=c, seed=seed, kinds=KINDS)
                print(
                    p.stem,
                    round(time.monotonic() - now, 1),
                    round(torch.cuda.max_memory_reserved() / 1e9, 1),
                    flush=True,
                )
        del eng


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    ap.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    args = ap.parse_args()
    run(["sense", "uci"][args.part], args.names)
