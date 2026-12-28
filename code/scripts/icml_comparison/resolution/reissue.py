"""Reissue daily forecasts when a partial calendar day precedes the target."""

import argparse
import os

import numpy as np
import torch
from functional import block_forecasts, start_model
from paired import OUT, load_data, wait_file


@torch.inference_mode()
def run(engine):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.manual_seed(9581)
    model, lev = start_model(engine)
    out = OUT / "daily"
    out.mkdir(exist_ok=True, parents=True)
    for k in ["sense_60m", "sense_30m"]:
        p = load_data(k)
        a = block_forecasts(
            model,
            engine,
            lev,
            p["ctx"].astype("float32"),
            int(p["horizon"]),
            int(p["gap"]),
            p["threshold"],
        )
        assert a["daily_lead"] == 2
        for key in ["block", "block_group"]:
            a[key][:, 0] = a[key][:, 0].clip(min=0)
        np.savez(out / f"{engine}_{k}.npz", **a, ids=p["ids"], lev=lev, threshold=p["threshold"])
        print(engine, k, flush=True)


def merge():
    for engine in ["base", "timestral", "timesfm"]:
        for k in ["sense_60m", "sense_30m"]:
            path = wait_file(OUT / engine / (k + ".npz"))
            with np.load(path) as f:
                a = dict(f)
            with np.load(wait_file(OUT / "daily" / f"{engine}_{k}.npz")) as f:
                for key in ["ids", "lev", "days"]:
                    np.testing.assert_array_equal(a[key], f[key])
                if engine != "timesfm":
                    np.testing.assert_array_equal(a["threshold"], f["threshold"])
                a.update(dict(f))
            assert int(a["daily_lead"]) == 2
            tmp = path.with_suffix(".update.npz")
            np.savez(tmp, **a)
            tmp.replace(path)
            print(engine, k, "aligned daily forecast", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine")
    name = p.parse_args().engine
    if name == "merge":
        merge()
    else:
        run(name)
