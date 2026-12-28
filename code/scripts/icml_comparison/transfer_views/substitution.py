"""Paired substitutions and selection at the original issue time, without retaining any weights."""

from transfer import OUT, save, ft, prepare, np, torch, argparse, time
import origins
from copy import deepcopy


def variations(x):
    week = x.clone()
    week[:, 336:351] = x[:, :15]
    mask = x.clone()
    mask[:, 336:351] = torch.nan
    assert torch.equal(week[:, 351:], x[:, 351:]) and torch.equal(mask[:, 351:], x[:, 351:])
    return {"repeat": week, "mask": mask}


def replay(src):
    raw, norm, *_ = ft.ordered(src)
    late, j, sf, *_ = ft.later(src)
    gpu = lambda z: torch.as_tensor(z.reshape(-1, 399), dtype=torch.float32, device="cuda")
    x = gpu(raw)
    sc = norm.repeat(2)
    future = gpu(late)[: len(j)]
    scorer = None
    for r in range(4):
        for i in range(5):
            out = OUT / "substitution" / f"{src}_bolt_{r}_{i}.npz"
            if out.exists():
                continue
            start = time.monotonic()
            ref = np.load(ft.files(src, r, i, "incumbent"))
            a, b, c, seed = ft.design(len(raw), r, i)
            draw = ft.plan(2 * a.sum(), seed)
            torch.manual_seed(seed + 40100)
            net = ft.network("tiny")
            inputs = ft.generate(raw[a].reshape(-1, 399), draw, "incumbent", "cuda")
            original = origins.evaluate
            valid = []

            def trace(m, *args):
                nonlocal checkpoint
                res = original(m, *args)
                v = res["cr"][b].mean(axis=(0, 1))
                if len(valid) < 11:
                    if not valid or v[0] < min(z[0] for z in valid):
                        checkpoint = deepcopy(m.state_dict())
                    valid.append(v)
                return res

            checkpoint = None
            origins.evaluate = trace
            try:
                at, curve, *_ = ft.fit(net, ft.views_for(raw, "incumbent"), norm, b, inputs)
            finally:
                origins.evaluate = original
            np.testing.assert_allclose(curve, ref["trace"], rtol=3e-6, atol=3e-6)
            assert at == ref["at"]
            owner = int(np.argmin(np.array(valid)[:, 0]) * 100)
            if scorer is None:
                scorer = ft.Scores(net)
            scorer.model.load_state_dict(net.state_dict())
            orig = scorer.score(x, sc, "incumbent")
            np.testing.assert_allclose(orig, ref["cr"], rtol=3e-6, atol=3e-6)
            res = {k: scorer.score(z, sc, "incumbent") for k, z in variations(x).items()}
            for v in res.values():
                assert np.isfinite(v).all()
                np.testing.assert_allclose(v[:, :2], orig[:, :2], rtol=0, atol=0)
            if owner == at:
                cr = orig[:, [1, -1]]
                fc = ref["future"][:, [1, -1]]
            else:
                scorer.model.load_state_dict(checkpoint)
                cr = scorer.score(x, sc, "native")
                fc = scorer.score(future, sf, "native")
            np.testing.assert_allclose(
                cr[b.repeat(2), 0].mean(), np.min(np.array(valid)[:, 0]), rtol=3e-6
            )
            save(out, **res, cr=cr, future=fc, at=at, owner=owner, valid=valid, train=a, test=c)
            print(out.stem, at, owner, round(time.monotonic() - start, 1), flush=True)
            del checkpoint, net
            ref.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    args = ap.parse_args()
    prepare()
    (OUT / "substitution").mkdir(exist_ok=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        replay(["sense", "uci"][args.part])
    torch.cuda.synchronize()
