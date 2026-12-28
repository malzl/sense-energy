"""Reproduce the two endpoints for random issue times and fill in the intermediate forecasts."""

import os
import argparse
import numpy as np
import torch
import forecast_transfer as ft

OLD = ft.OUT
OUT = OLD.parent / "issue_bolt"


def main(part, sources):
    ft.OUT = OUT
    ft.CURVES = (*ft.CURVES, "uniform")
    ft.ARMS = ("uniform",)
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    for src in sources:
        if part is not None and (src == "uci") != part:
            continue
        path = OUT / f"{src}-initial.npz"
        if path.exists():
            continue
        seq, jf, scale, _, _ = ft.later(src)
        rows = torch.as_tensor(
            seq.reshape(-1, 399)[: len(jf)], device="cuda", dtype=torch.float32
        )
        model = ft.network("tiny")
        sc = ft.Scores(model)
        cr = sc.score(rows, scale, "incumbent")
        assert np.isfinite(cr).all()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, future=cr.astype("f"), times=ft.assessment("incumbent"))
        tmp.replace(path)
        print(src, cr.shape, cr.mean(0), flush=True)
        del sc, model, rows
    ft.run(argparse.Namespace(part=part, sources=sources))
    for f in (OUT / "folds").glob("*.npz"):
        with np.load(f) as d, np.load(OLD / "folds" / f.name) as orig:
            for a in ("at", "seed", "train", "test", "val", "order", "used", "unique"):
                np.testing.assert_array_equal(d[a], orig[a])
            for a in ("cr", "future"):
                np.testing.assert_allclose(
                    d[a][:, [1, -1]], orig[a], rtol=3e-6, atol=3e-6
                )
            np.testing.assert_allclose(d["trace"], orig["trace"], rtol=3e-6, atol=3e-6)
    print("ENDPOINTS VERIFIED", part, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[0, 1])
    ap.add_argument(
        "--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES)
    )
    cfg = ap.parse_args()
    assert (
        os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1")
        and torch.cuda.device_count() == 1
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        main(cfg.part, cfg.sources)
    torch.cuda.synchronize()
