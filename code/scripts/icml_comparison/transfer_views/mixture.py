"""Paired continued training, with or without the earlier evaluation targets."""

import transfer as tr
from dual import D
from transfer import argparse, ft, np, prepare, save, time, torch

# isort: split
# Import the local modules after transfer adds the experiment paths.
import sampling


def setup(src, r):
    d = sampling.read(src)
    raw, sc, ids, g, day = ft.ordered(src)
    j = ids.repeat(2)
    times = day.reshape(-1, 1) * 48 + np.arange(48)
    assert times.max() < d["ends"][0] and times.min() > d["ends"][0] - sampling.WINDOW
    mark = np.zeros(d["x"].shape, dtype="i")
    mark[j[:, None], times] = 1
    z = np.pad(np.cumsum(mark, axis=1), [(0, 0), (1, 0)])
    end = d["ends"][0]
    starts = np.arange(end - sampling.WINDOW, end - sampling.H + 1)
    clean = (z[:, starts + sampling.H] == z[:, starts - sampling.C]) & d["good"][:, starts]
    good = [starts[x] for x in clean]
    assert min(map(len, good)) >= 1
    # Fresh split by series, half on either side, swapped under the complementary run.
    rng = np.random.default_rng([81025, r, int(src == "uci")])
    d["fold"] = rng.permutation(len(d["x"])) % 2
    inputs = torch.tensor(raw.reshape(-1, 399), dtype=torch.float32, device="cuda")
    short = inputs.clone()
    short[:, :240] = torch.nan
    return dict(
        data=d,
        ids=j,
        times=times,
        prefix=z,
        good=good,
        inputs=inputs,
        short=short,
        sc=sc.repeat(2),
        raw=torch.as_tensor(d["x"], dtype=torch.float32, device="cuda"),
    )


def samples(d, f, r, filtered, src):
    seed = 89101 + int(src == "uci") + r * 20
    stream = sampling.blocks(d["data"], f, 0, seed)
    rng = np.random.default_rng([817, seed, f])
    z = d["prefix"]
    good = d["good"]
    size = np.array(list(map(len, good)))
    pool = np.concatenate(good)
    off = size.cumsum() - size
    cnt = np.zeros_like(d["data"]["x"], dtype=np.int32)
    for site, origin in stream:
        bad = z[site, origin + 64] != z[site, origin - 336]
        at = origin.copy()
        if filtered:
            k = site[bad]
            at[bad] = pool[off[k] + (rng.random(len(k)) * size[k]).astype(int)]
            assert np.all(z[site, at + 64] == z[site, at - 336])
        assert np.array_equal(at[~bad], origin[~bad])
        assert np.all(d["data"]["fold"][site] == f)
        np.add.at(cnt, (site, at), 1)
        np.add.at(cnt, (site, at + 64), -1)
        dose = cnt.cumsum(1)[d["ids"][:, None], d["times"]]
        assert not filtered or dose.max() == 0
        batch = d["raw"][
            torch.as_tensor(site, device="cuda")[:, None],
            torch.as_tensor(at, device="cuda")[:, None] + torch.arange(-336, 64, device="cuda"),
        ]
        assert batch[:, 336:].isfinite().all() and (batch[:, :336].isfinite().sum(1) >= 269).all()
        yield torch.nn.functional.pad(batch, (15, 0), value=torch.nan), dose, bad.sum()


def run(part):
    prepare()
    dest = D / "mixed"
    dest.mkdir(exist_ok=True, parents=True)
    eng = tr.Engine("bolt")
    for r in range(4):
        data = {s: setup(s, r) for s in ["sense", "uci"]}
        f = part
        for cond in ("open", "omit"):
            p = dest / f"{r}_{f}_{cond}.npz"
            if p.exists():
                continue
            now = time.monotonic()
            streams = {s: samples(d, f, r, cond == "omit", s) for s, d in data.items()}
            eng.reset(9071 + 20 * r + f)
            items = {}
            for ep in range(1, 5):
                blocks = {s: next(u) for s, u in streams.items()}
                bank = torch.cat([v[0] for v in blocks.values()])
                ix = np.random.default_rng([41629, r, f, ep]).permutation(len(bank))
                bank = bank[torch.as_tensor(ix, device="cuda")].view(-1, 128, 415)
                eng.train(bank, 0, reset=False)
                if ep in sampling.DOSES:
                    for s, d in data.items():
                        scores = eng.score(d["inputs"], d["sc"], [15, 0], "lead", 48)
                        short = eng.score(d["short"], d["sc"], [15], "lead", 48)
                        items[f"{s}_loss_{ep}"] = np.column_stack([short, scores])
                        items[f"{s}_dose_{ep}"] = blocks[s][1].astype("i")
                        mask = d["data"]["fold"][d["ids"]] == f
                        assert blocks[s][1][~mask].max() == 0
                        items[s + "_mask"] = mask
                print(p.stem, ep, round(time.monotonic() - now, 1), flush=True)
            save(p, **items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=(0, 1))
    run(ap.parse_args().part)
