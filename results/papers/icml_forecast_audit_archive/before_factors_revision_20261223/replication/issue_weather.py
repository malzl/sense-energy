"""Transfer to temperatures, preserving the numbers of input and target readings."""

from functools import lru_cache
import argparse
import os
import numpy as np
import forecast_transfer as ft

OUT = ft.OUT.parent / "issue_weather"
ARMS = ("incumbent", "uniform", "midnight", "native")


@lru_cache(maxsize=1)
def episodes():
    from noaa import load

    x, _ = load()
    assert x.shape == (8760, 64)
    # First later target 1 October UTC. Each episode spans [day*24 - 351, day*24 + 47].
    cut = 273
    days = np.arange(15, 364)
    ok = np.isfinite(x[days[:, None] * 24 + np.arange(-351, 48)]).all(1)
    pairs = []
    for j in range(len(x[0])):
        first = 15
        for d in days[:-28][ok[:-28, j] & ok[28:, j]]:
            if d >= first and d + 28 + 17 <= cut:
                pairs.append((j, d))
                first = d + 45
    j, day = np.array(pairs).T
    ix = day[:, None] + np.array([0, 28])
    raw = x[ix[:, :, None] * 24 + np.arange(-351, 48), j[:, None, None]].astype("f")
    # Non-overlapping two-day outcomes in the last quarter. Input histories may overlap.
    sample = np.flatnonzero((days >= cut) & ((days - cut) % 2 == 0))
    k, jf = np.nonzero(ok[sample])
    dayf = days[sample[k]]
    seq = x[dayf[:, None] * 24 + np.arange(-351, 48), jf[:, None]].astype("f")
    assert np.isfinite(raw).all() and np.isfinite(seq).all()
    assert ix.max() * 24 + 47 < dayf.min() * 24 - 351
    for site in np.unique(j):
        assert np.diff(np.sort(ix[j == site].ravel())).min() >= 17
    if len(jf) % 2:
        seq = np.concatenate([seq, seq[-1:]])
    # A constant divisor of 100 cancels the scale factor. CRPS remains in degrees C.
    return (
        (raw, np.full(len(j), 100.0), j, j, ix),
        (seq.reshape(-1, 2, 399), jf, np.full(len(jf), 100.0), jf, dayf),
    )


def main(part):
    import torch

    assert torch.cuda.device_count() == 1
    ft.OUT = OUT
    OUT.mkdir(exist_ok=True, parents=True)
    ft.ordered = lambda _: episodes()[0]
    ft.later = lambda _: episodes()[1]
    ft.CURVES = ft.ARMS = ARMS
    init = OUT / "noaa-initial.npz"
    if part in (None, 0) and not init.exists():
        torch.set_num_threads(1)
        seq, jf, scale, _, _ = episodes()[1]
        rows = torch.as_tensor(
            seq.reshape(-1, 399)[: len(jf)], device="cuda", dtype=torch.float32
        )
        sc = ft.Scores(ft.network("tiny"))
        cr = sc.score(rows, scale, "incumbent")
        assert np.isfinite(cr).all()
        tmp = init.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, future=cr.astype("f"), times=ft.assessment("incumbent"))
        tmp.replace(init)
        del sc, rows
    ft.run(argparse.Namespace(part=part, sources=["noaa"]))


if __name__ == "__main__":
    import torch

    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[0, 1])
    cfg = ap.parse_args()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        main(cfg.part)
    torch.cuda.synchronize()
