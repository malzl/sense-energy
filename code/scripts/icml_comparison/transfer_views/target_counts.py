"""Count every target reading, including under partial 63-step windows."""

import transfer as tr
from dual import D
from transfer import argparse, np, order, prepare, save, split, time, torch, trainbank

DOSES = [1, 4, 16, 64]
ARMS = ["fixed", "redraw", "assigned", "alternate", "windows", "window_fixed"]
LAGS = np.arange(15, -1, -1)


def origins(ids, seed, arm):
    n = len(ids) // 64
    ix = ids[ids >= 0].reshape(64, -1)[0]
    sorted_ids = np.sort(ix)
    assert np.array_equal(
        np.sort(ids[ids >= 0].reshape(64, -1), 1), np.broadcast_to(sorted_ids, (64, len(ix)))
    )
    assign = np.zeros(sorted_ids[-1] + 1, dtype=np.int64)
    assign[np.random.default_rng([51043, seed]).permutation(ix)[: len(ix) // 2]] = 15
    z = assign[ids.clip(min=0)]
    if arm == "fixed":
        return np.full_like(ids, 15)
    if arm == "assigned":
        return z
    if arm == "alternate":
        z = z.reshape(64, n, -1)
        z[1::2] = 15 - z[1::2]
        return z.reshape(ids.shape)
    if arm == "redraw":
        return np.random.default_rng([5931, seed]).integers(16, size=ids.shape)
    return np.random.default_rng([5837, seed]).integers(337, size=ids.shape)


class Partial(tr.Engine):
    # The first 128 examples are the sampled crops. Extra slots allow a second
    # context for each crop that reaches the target day. Keep loss per crop fixed.
    def step(self):
        if self.batch.size(0) == 128:
            self.batch = self.batch.repeat(2, 1)[:192].contiguous()
        self.opt.zero_grad(set_to_none=True)
        loss = tr.forward(self.model, "bolt", self.batch[:, :351], self.batch[:, 351:]) * 1.5
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss


def windowbank(x, ids, pos, moved):
    # For crop start p, target day indices are 351..398, labels p..p+62.
    n = len(ids)
    assert pos.max() <= 336
    hit = np.sum((pos >= 289) & (ids >= 0), axis=1)
    assert hit.max() <= 64
    rows = np.column_stack([ids, np.full((n, 64), -1, dtype=int)])
    starts = np.column_stack([pos, np.full((n, 64), 336, dtype=int)])
    cols = np.zeros_like(rows)
    if moved:
        r, c = np.nonzero((pos >= 289) & (ids >= 0))
        slot = 128 + np.arange(len(r)) - (np.cumsum(hit) - hit)[r]
        rows[r, slot] = ids[r, c]
        cols[r, slot] = pos[r, c] + 63 - 351
    out = []
    for take in np.array_split(np.arange(n), 16):
        ix = torch.as_tensor(rows[take].ravel(), device=x.device)
        raw = x[ix.clamp_min(0)]
        p = torch.as_tensor(starts[take].reshape(-1, 1), device=x.device)
        col = torch.arange(-351, 0, device=x.device) + p
        history = torch.where(col >= 0, raw.gather(1, col.clamp_min(0)), torch.nan)
        ycol = torch.arange(64, device=x.device) + p
        normal = torch.arange(len(ix), device=x.device)[:, None] % 192 < 128
        length = torch.as_tensor(cols[take].reshape(-1, 1), device=x.device)
        common = (ycol < 351) if moved else (ycol < 399)
        valid = (ix[:, None] >= 0) & torch.where(
            normal, (ycol < p + 63) & common, (ycol >= 351) & (ycol < 351 + length)
        )
        labels = torch.where(valid, raw.gather(1, ycol.clamp_max(398)), torch.nan)
        assert np.array_equal(
            valid.view(-1, 192, 64).sum((1, 2)).cpu().numpy(), (ids[take] >= 0).sum(1) * 63
        )
        out.append(torch.cat([history, labels], axis=1).view(-1, 192, 415))
    return torch.cat(out)


def run(src, arms):
    prepare()
    (D / "coverage").mkdir(exist_ok=True, parents=True)
    x, sc, _, _ = tr.data(src)
    active = None
    for arm in arms:
        sample = arm.startswith("window")
        if active != sample:
            eng = Partial("bolt") if sample else tr.Engine("bolt")
            active = sample
        for r in range(4):
            for i in range(5):
                p = D / "coverage" / f"{src}_{arm}_{r}_{i}.npz"
                if p.exists():
                    continue
                t = time.monotonic()
                a, b, c, seed = split(len(x), r, i)
                ids = order(a, seed, 64)
                pos = origins(ids, seed, arm)
                bank = (
                    windowbank(x, ids, pos, arm == "window_fixed")
                    if sample
                    else trainbank(x, ids, pos, "lead", 48)
                )
                per = len(bank) // 64
                cr = []
                exposure = []
                occ = []
                last = 0
                eng.reset(seed)
                for dose in DOSES:
                    eng.train(bank[per * last : per * dose], seed, reset=False)
                    assert max(v["step"].item() for v in eng.opt.state.values()) == per * dose
                    z = eng.score(x, sc, [15, 0], "lead", 48)
                    if arm == "fixed" and dose == 16:
                        with np.load(tr.OUT / "folds" / f"{src}_bolt_fixed_{r}_{i}.npz") as prev:
                            np.testing.assert_allclose(z, prev["cr"], atol=2.0e-5, rtol=2.0e-5)
                    v = pos[: per * dose]
                    ix = ids[: per * dose]
                    ok = ix >= 0
                    assert np.array_equal(np.bincount(ix[ok], minlength=len(a)), a * dose)
                    if sample:
                        labels = np.array([np.sum(v[ok] >= 289 + k) for k in range(48)])
                        touched = np.unique(ix[(v >= 289) & ok])
                        last_seen = np.unique(ix[(v == 336) & ok])
                    else:
                        labels = np.full(48, a.sum() * dose)
                        touched = last_seen = np.flatnonzero(a)
                        if arm == "alternate" and dose > 1:
                            assert np.array_equal(
                                np.bincount(ix[ok & (v == 0)], minlength=len(a)), a * (dose // 2)
                            )
                    exposure.append(labels)
                    occ.append([len(touched), len(last_seen)])
                    cr.append(z)
                    last = dose
                save(
                    p,
                    cr=np.stack(cr),
                    train=a,
                    test=c,
                    doses=np.array(DOSES),
                    seed=seed,
                    exposure=exposure,
                    touched=occ,
                )
                print(
                    p.stem,
                    round(time.monotonic() - t, 1),
                    round(torch.cuda.max_memory_reserved() / 1e9, 1),
                    flush=True,
                )
                del bank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    ap.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = ap.parse_args()
    run(["sense", "uci"][args.part], args.arms)
