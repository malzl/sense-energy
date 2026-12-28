"""One additional schedule in the original seven-model comparison. Never edit its files."""

from transfer import ug, OUT, torch, np, prepare, argparse
import gc


def draw(folds, i, a, b):
    plan, ids = original(folds, i, a, b)
    # All seven configurations support 63 leads. At 16:00 a complete target needs 64.
    starts = np.random.default_rng([840 + i, 142137]).integers(336, 352, size=ids.shape)
    plan["random"] = starts
    assert np.array_equal(np.sort(ids, axis=1), np.tile(np.sort(ids[0]), (16, 1)))
    assert starts.min() == 336 and starts.max() == 351
    return plan, ids


original = ug.training_plan


def run(args):
    prepare()
    torch.cuda.set_per_process_memory_fraction(0.47)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    ug.WEIGHTS = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")
    ug.training_plan = draw
    folder = OUT / "random"
    folder.mkdir(exist_ok=True)
    src = ug.SOURCES[args.part]
    dataset = ug.splits(src)
    for name in args.models:
        eng = None
        for decay in args.decays:
            for i in range(5):
                p = folder / f"{name}-{src}-{i}-random-{decay}.npz"
                if p.exists():
                    continue
                if eng is None:
                    eng = ug.Engine(name)
                eng.sweep(src, dataset, i, "random", decay, p)
                with np.load(p) as x, np.load(ug.pathof(name, src, i, "early", decay)) as y:
                    for k in ("train", "test", "val", "rates", "epochs", "steps"):
                        np.testing.assert_array_equal(x[k], y[k])
                    np.testing.assert_allclose(x["cr"][0, 0], y["cr"][0, 0], atol=2e-5, rtol=2e-5)
        del eng
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decays", nargs="+", choices=ug.DECAYS, default=ug.DECAYS)
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    ap.add_argument(
        "--models",
        nargs="+",
        choices=ug.MODELS,
        default=["linear", "patch", "ttm", "bolt_tiny", "bolt_mini", "c2_lora", "c2"],
    )
    run(ap.parse_args())
