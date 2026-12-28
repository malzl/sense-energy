"""Reproduce the selected original Chronos-2 checkpoint and rescore changed histories."""

from transfer import OUT, ft, save, torch, np, prepare, argparse, time
from substitution import variations
import issue_c2 as cc


def replay(src):
    prepare()
    torch.cuda.set_per_process_memory_fraction(0.60)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    raw, norm, *_ = ft.ordered(src)
    x = torch.tensor(raw.reshape(-1, 399), dtype=torch.float32, device="cuda")
    sc = norm.repeat(2)
    eng = cc.Run()
    for r in range(4):
        for i in range(5):
            out = OUT / "substitution" / f"{src}_c2_{r}_{i}.npz"
            if out.exists():
                continue
            start = time.monotonic()
            ref = np.load(cc.OUT / "folds" / f"{src}-r{r}-f{i}-incumbent.npz")
            a, b, c, seed = ft.design(len(raw), r, i)
            at = int(ref["at"])
            ids, pos = cc.plan(a.sum() * 2, seed, "incumbent")
            bank = cc.bank(x[torch.as_tensor(a.repeat(2), device=x.device)], ids, pos, "incumbent")
            eng.reset(seed)
            for s in range(at):
                eng.x.copy_(bank[s])
                eng.lr.copy_(eng.rates[s])
                eng.graph.replay()
            if at:
                assert eng.loss.isfinite().all()

            def changes(z):
                cr = np.empty((len(x), len(cc.TIMES)))
                for mask in [b.repeat(2), ~b.repeat(2)]:
                    block = z[torch.as_tensor(mask, device=x.device)]
                    cr[mask] = np.column_stack(
                        [eng.curves(block, sc[mask], np.array([t]))[:, 0] for t in cc.TIMES]
                    )
                return cr

            cr = changes(x)
            np.testing.assert_allclose(cr, ref["cr"], rtol=3e-6, atol=3e-6)
            res = {k: changes(z) for k, z in variations(x).items()}
            for v in res.values():
                assert np.isfinite(v).all()
                np.testing.assert_allclose(v[:, :2], cr[:, :2], rtol=0, atol=0)
            save(out, **res, at=at, train=a, test=c)
            print(
                out.stem,
                at,
                round(time.monotonic() - start, 1),
                round(torch.cuda.max_memory_reserved() / 1e9, 2),
                flush=True,
            )
            del bank
            ref.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    args = ap.parse_args()
    (OUT / "substitution").mkdir(exist_ok=True, parents=True)
    replay(["sense", "uci"][args.part])
