"""What transfers between forecasts of the same target? One private fold file per fit."""

import argparse
import copy
import hashlib
import os
import time

import numpy as np
import torch

from allocation import DEST, evaluate, get_views, network
from forward import later, ordered
from origins import SOURCES, fit, indices

OUT = DEST / "forecast_transfer"
ARMS = (
    "incumbent",
    "midnight",
    "uniform",
    "native",
    "early",
    "aligned_early",
    "aligned_incumbent",
    "all_leads",
)
ALIGNED = ("aligned_early", "aligned_incumbent")
CURVES = ("incumbent", "midnight", "early", *ALIGNED)
REPEATS = 4
POSITION = {
    "early": 335,
    "incumbent": 336,
    "aligned_early": 335,
    "aligned_incumbent": 336,
    "all_leads": 336,
    "midnight": 351,
}


def design(n, rep, fold):
    groups = np.array_split(np.random.default_rng([619001, rep]).permutation(n), 5)
    test = np.isin(np.arange(n), groups[fold])
    val = np.isin(np.arange(n), groups[(fold + 1) % 5])
    train = ~(test | val)
    seed = 619100 + rep * 10 + fold
    return train, val, test, seed


def plan(n, seed):
    series, sampled = indices(n, seed)
    assert sampled.min() >= 0 and sampled.max() <= 336 and len(np.unique(series)) == n
    uniform = np.random.default_rng([seed, 62020]).integers(335, 352, len(series))
    return series, sampled, uniform


def generate(v, draw, arm, device):
    series, sampled, uniform = draw
    if arm == "uniform":
        pos = uniform
    elif arm == "native":
        pos = sampled
    else:
        pos = np.full_like(series, POSITION[arm])
    aligned = arm in ALIGNED
    nctx = (
        351
        if aligned or arm == "uniform"
        else 336
        if arm == "native"
        else POSITION[arm]
    )
    if aligned:
        col = np.broadcast_to(np.arange(nctx), (len(series), nctx))
    else:
        col = pos[:, None] + np.arange(-nctx, 0)
    x = v[series[:, None], col.clip(min=0)]
    x[(col < 0) | (col >= pos[:, None])] = np.nan
    assert (np.isfinite(x).sum(1) == pos).all()
    y = np.full((len(series), 64), np.nan, dtype="f")
    if arm in ("native", "all_leads"):
        y[:, :63] = v[series[:, None], pos[:, None] + np.arange(63)]
        assert (pos + 63 <= 399).all()
    else:
        shift = 351 - pos if not aligned else np.zeros_like(pos)
        y[np.arange(len(y))[:, None], shift[:, None] + np.arange(48)] = v[series, 351:]
        assert np.array_equal(y[np.isfinite(y)].reshape(-1, 48), v[series, 351:])
    return (
        torch.as_tensor(x, device=device),
        torch.as_tensor(y, device=device),
        np.arange(len(series)).reshape(-1, 32),
        series,
        pos,
    )


def views_for(raw, arm):
    a, b, y, meta = get_views(raw, "issue")
    if arm in ALIGNED:
        a = b.clone()
        a[:, :, 336:] = torch.nan
        meta = (0, 1)
    return a, b, y, meta


def assessment(arm):
    # Number of complete half hours available at each issue time.
    return np.arange(335, 352) if arm in CURVES else np.array([336, 351])


class Scores:
    """Use one graph per exact input length and the same discrete CRPS as allocation.metrics."""

    def __init__(self, net):
        self.model = copy.deepcopy(net).eval()
        self.graphs = {}
        self.weights = torch.tensor(
            [0.15] + [0.1] * 7 + [0.15], device="cuda", dtype=torch.float64
        )
        self.center = self.weights.cumsum(0) * 2 - 1 - self.weights

    def prepare(self, width, stride):
        # Match the stride of get_views(), including the contiguous masked copy.
        # Reduction kernels for contiguous arrays can round the scale differently.
        x = torch.randn(256, stride, device="cuda")[:, :width]

        def predict():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(context=x).quantile_preds

        for _ in range(3):
            predict()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = predict()
        g.replay()
        torch.testing.assert_close(y, predict(), rtol=0, atol=0)
        self.graphs[width, stride] = g, x, y

    @torch.no_grad()
    def score(self, rows, norm, arm):
        n = len(rows)
        assert rows.shape == (n, 399) and len(norm) == n
        cutoffs = assessment(arm)
        aligned = arm in ALIGNED
        out = torch.empty((len(rows), len(cutoffs)), device="cuda", dtype=torch.float64)
        truth = rows[:, 351:].double()
        for k, pos in enumerate(cutoffs):
            width = 351 if aligned else int(pos)
            offset = 0 if aligned else int(351 - pos)
            assert offset + 48 <= 64
            stride = 351 if aligned and pos < 351 else 399
            if (width, stride) not in self.graphs:
                self.prepare(width, stride)
            g, x, y = self.graphs[width, stride]
            for j in range(0, len(rows), 256):
                z = x[: min(256, n - j)]
                z.copy_(rows[j : j + 256, :width])
                if aligned:
                    z[:, pos:] = torch.nan
                if len(z) == 256:
                    g.replay()
                    q = y
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        q = self.model(context=z).quantile_preds
                pred = (
                    q[:, :, offset : offset + 48]
                    .transpose(-1, -2)
                    .double()
                    .sort(-1)
                    .values
                )
                dev = (pred - truth[j : j + 256, :, None]).abs()
                out[j : j + 256, k] = (
                    ((dev - pred * self.center) * self.weights).sum(-1).mean(-1)
                )
        return out[:n].cpu().numpy() * 100 / np.asarray(norm, dtype=float)[:, None]


def files(src, rep, fold, arm):
    return OUT / "folds" / f"{src}-r{rep}-f{fold}-{arm}.npz"


def one(net, scorer, arm, record, train, val, test, seed, draw, d, rep, fold):
    raw, norm, tensor, future, scale = d
    endpoints = views_for(raw, arm)
    batch = generate(raw[train].reshape(-1, 399), draw, arm, "cuda")
    clock = time.monotonic()
    at, trace, count, uniq = fit(net, endpoints, norm, val, batch)
    assert len(trace) == 11 and at == 100 * trace.argmin()
    tick = time.monotonic()
    if scorer is None:
        scorer = Scores(net)
    scorer.model.load_state_dict(net.state_dict())
    cr = scorer.score(tensor, norm.repeat(2), arm)
    times = assessment(arm)
    ref = evaluate(net, endpoints, norm)["cr"].reshape(-1, 2)
    both = cr[:, np.isin(times, [336, 351])]
    np.testing.assert_allclose(both, ref, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(
        both[val.repeat(2)].mean(), trace.min(), rtol=3e-6, atol=3e-6
    )
    later_cr = scorer.score(future, scale, arm)
    assert np.isfinite(later_cr).all() and np.isfinite(cr).all()
    assert min(later_cr.min(), cr.min()) >= -1.0e-6
    pos = batch[-1][: at * 32]
    used = np.bincount(pos, minlength=352)
    assert used.sum() == at * 32 and count == used[336]
    source = record.name.split("-")[0]
    tmp = record.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(
            file,
            cr=cr.astype("f"),
            future=later_cr.astype("f"),
            times=times,
            src=source,
            arm=arm,
            rep=rep,
            fold=fold,
            train=train,
            test=test,
            val=val,
            seed=seed,
            at=at,
            trace=trace,
            used=used,
            unique=uniq,
            order=hashlib.sha256(draw[0].tobytes()).hexdigest(),
        )
    tmp.replace(record)
    print(
        "SAVED",
        record.stem,
        "at",
        at,
        "train",
        round(tick - clock, 2),
        "score",
        round(time.monotonic() - tick, 2),
        "GB",
        round(torch.cuda.max_memory_reserved() / 1.0e9, 2),
        flush=True,
    )
    return scorer


def run(cfg):
    assert (
        os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1")
        and torch.cuda.device_count() == 1
    )
    torch.cuda.set_per_process_memory_fraction(
        9 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    data = {}
    for src in cfg.sources:
        raw, norm, _j, _g, day = ordered(src)
        seq, jf, scale, _ug, ud = later(src)
        assert day.max() * 48 + 47 < ud.min() * 48 - 351
        assert np.isfinite(raw).all() and np.isfinite(seq).all()

        def gpu(x):
            return torch.as_tensor(
                x.reshape(-1, 399), dtype=torch.float32, device="cuda"
            )

        data[src] = raw, norm, gpu(raw), gpu(seq)[: len(jf)], scale
    scorer = None
    for rep in range(REPEATS):
        for i in range(5):
            for src in cfg.sources:
                if cfg.part is not None and (i + rep + (src == "uci")) % 2 != cfg.part:
                    continue
                pending = [a for a in ARMS if not files(src, rep, i, a).is_file()]
                if not pending:
                    continue
                raw = data[src][0]
                train, val, test, seed = design(len(raw), rep, i)
                draw = plan(2 * train.sum(), seed)
                for arm in pending:
                    torch.manual_seed(seed + 40100)
                    net = network("tiny")
                    assert (
                        net.chronos_config.input_patch_size == 16
                        and net.chronos_config.prediction_length == 64
                    )
                    scorer = one(
                        net,
                        scorer,
                        arm,
                        files(src, rep, i, arm),
                        train,
                        val,
                        test,
                        seed,
                        draw,
                        data[src],
                        rep,
                        i,
                    )
                    del net


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    ap.add_argument(
        "--part", type=int, choices=[0, 1], help="Complementary halves for two devices."
    )
    cfg = ap.parse_args()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(cfg)
    torch.cuda.synchronize()
