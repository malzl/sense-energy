"""Paired batches for both issue times, with the original Chronos-Bolt selection rule."""

from transfer import OUT, argparse, ft, np, prepare, save, time, torch

# isort: split
# Import the local modules after transfer adds the experiment paths.
import origins

D = OUT / "paired_times"
ARMS = ["observed", "missing", "copied"]


def change(x, mode):
    if mode == "observed":
        return x
    z = x.copy()
    if mode == "missing":
        z[..., 336:351] = np.nan
    elif mode == "copied":
        z[..., 336:351] = x[..., :15]
    else:
        raise ValueError(mode)
    np.testing.assert_array_equal(z[..., 351:], x[..., 351:])
    return z


def batches(n, seed):
    rng = np.random.default_rng([seed, 37109])
    count = 16000
    ids = np.concatenate([rng.permutation(n) for _ in range((n + count - 1) // n)])[:count]
    assert len(set(ids[:1600])) == n
    pair = np.repeat(ids, 2)
    positions = np.tile([336, 351], count)
    return pair, positions


def make_inputs(x, idx, pos):
    end = pos[:, None] + np.arange(-351, 0)
    context = np.where(end >= 0, x[idx[:, None], end.clip(min=0)], np.nan)
    y = np.full((len(idx), 64), np.nan, dtype="f")
    y[np.arange(len(y))[:, None], 351 - pos[:, None] + np.arange(48)] = x[idx, 351:]
    assert np.array_equal(idx[::2], idx[1::2])
    np.testing.assert_array_equal(context[::2, 15:], context[1::2, :336])
    np.testing.assert_array_equal(y[::2, 15:63], y[1::2, :48])
    assert np.all(np.isfinite(y).sum(1) == 48)
    return (
        torch.as_tensor(context, device="cuda", dtype=torch.float32),
        torch.as_tensor(y, device="cuda"),
        np.arange(len(idx)).reshape(-1, 32),
        idx,
        pos,
    )


def run(src):
    prepare()
    (D / "fits").mkdir(exist_ok=True, parents=True)
    raw, norm, _, _, day = ft.ordered(src)
    late, j, sf, _, df = ft.later(src)
    assert day.max() * 48 + 47 < df.min() * 48 - 351
    scorer = None
    for r in range(4):
        for i in range(5):
            a, b, c, seed = ft.design(len(raw), r, i)
            idx, pos = batches(2 * a.sum(), seed)
            for mode in ARMS:
                p = D / "fits" / f"{src}_{r}_{i}_{mode}.npz"
                if p.exists():
                    continue
                now = time.monotonic()
                torch.manual_seed(seed + 40100)
                net = ft.network("tiny")
                x = change(raw, mode)
                inputs = make_inputs(x[a].reshape(-1, 399), idx, pos)
                history = []
                original = origins.evaluate

                def traced(m, *args, original=original, history=history):
                    result = original(m, *args)
                    if len(history) < 11:
                        history.append(result["cr"].reshape(-1, 2))
                    return result

                origins.evaluate = traced
                try:
                    at, trace, count, unique = ft.fit(
                        net, ft.views_for(x, "incumbent"), norm, b, inputs
                    )
                finally:
                    origins.evaluate = original
                cr = np.stack(history)
                assert np.isfinite(cr).all() and len(cr) == 11
                assert count == at * 16 and (at == 0 or unique == 2 * a.sum())
                np.testing.assert_allclose(cr[:, b.repeat(2)].mean((1, 2)), trace, atol=1.0e-7)
                if scorer is None:
                    scorer = ft.Scores(net)
                scorer.model.load_state_dict(net.state_dict())
                old = torch.as_tensor(x.reshape(-1, 399), device="cuda", dtype=torch.float32)
                np.testing.assert_allclose(
                    scorer.score(old, norm.repeat(2), "native"), cr[at // 100], atol=3e-6, rtol=3e-6
                )
                future = torch.as_tensor(
                    change(late, mode).reshape(-1, 399)[: len(j)],
                    device="cuda",
                    dtype=torch.float32,
                )
                fc = scorer.score(future, sf, "native")
                assert np.isfinite(fc).all()
                save(
                    p,
                    cr=cr.astype("f"),
                    future=fc.astype("f"),
                    at=at,
                    trace=trace,
                    train=a,
                    val=b,
                    test=c,
                    seed=seed,
                    covers=unique,
                    draws=count,
                    per_day=np.bincount(idx[: at * 32 : 2], minlength=2 * a.sum()),
                )
                print(
                    p.stem,
                    at,
                    round(time.monotonic() - now, 2),
                    round(torch.cuda.max_memory_reserved() / 1e9, 2),
                    flush=True,
                )
                del inputs, net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    args = ap.parse_args()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(["sense", "uci"][args.part])
    torch.cuda.synchronize()
