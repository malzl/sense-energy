"""Keep the adapter scale, layers, training examples and optimiser fixed across ranks."""

from transfer import OUT, ug as grid, prepare, np, torch, save, argparse
from peft import get_peft_model, LoraConfig
import time, gc

original = grid.build


def build(rank):
    net = original("c2")
    net = get_peft_model(
        net,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            target_modules=["self_attention." + a for a in ("q", "v", "k", "o")]
            + ["output_patch_embedding.output_layer"],
        ),
    )
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 1206912 * rank // 8
    return net


def one(eng, src, data, i, arm, rank, out):
    st = time.monotonic()
    raw, norm, folds, a, b, future, fnorm = data
    train, val, test = grid.masks(folds, i)
    plan, ids = grid.training_plan(folds, i, a, b)
    x = torch.tensor(raw, device="cuda", dtype=torch.float32)
    bank = grid.make_train(
        x, torch.as_tensor(plan[arm], device="cuda"), torch.as_tensor(ids, device="cuda"), arm
    )
    width = (-bank.size(1)) % eng.bs
    if width:
        r = bank[:, :width].clone()
        r[:, :, 351:] = torch.nan
        bank = torch.cat((bank, r), dim=1)
    bank = bank.view(16, -1, eng.bs, 415)
    eng.reset(840 + i)
    eng.lr.fill_(1e-4)
    for k in range(8):
        eng.net.train()
        for v in bank[k]:
            eng.x.copy_(v)
            eng.graph.replay()
    assert torch.isfinite(eng.loss).all()
    cr = eng.evaluate(x, norm)
    assert np.isfinite(cr).all()
    if rank == 8:
        ref = np.load(grid.pathof("c2_lora", src, i, arm, "flat"))
        target = ref["cr"][grid.RATES.index(4), grid.EPOCHS.index(8)]
        np.testing.assert_allclose(cr, target, rtol=2e-5, atol=2e-5)
    save(out, cr=cr, train=train, test=test, val=val, rank=rank)
    print(out.stem, round(time.monotonic() - st, 2), flush=True)


def main(part):
    prepare()
    torch.cuda.set_per_process_memory_fraction(0.35)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    grid.WEIGHTS = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")
    src = grid.SOURCES[part]
    data = grid.splits(src)
    dest = OUT / "rank"
    dest.mkdir(exist_ok=True)
    for rank in [8, 2, 32]:
        grid.build = lambda name: build(rank)
        eng = None
        for arm in ("all_leads", "late"):
            for i in range(5 if rank != 8 else 1):
                out = dest / f"{src}_{rank}_{arm}_{i}.npz"
                if out.exists():
                    continue
                if eng is None:
                    eng = grid.Engine("c2_lora")
                one(eng, src, data, i, arm, rank, out)
        del eng
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    main(ap.parse_args().part)
