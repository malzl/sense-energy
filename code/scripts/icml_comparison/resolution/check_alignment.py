"""Verify equal physical histories, horizons, inputs, thresholds and path counts."""

import argparse
import json

import numpy as np
import pandas as pd
from aligned import ROOT, digest
from paired import blocks, load_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs-only", action="store_true")
    args = p.parse_args()
    panel = json.loads((ROOT / "alignment.json").read_text())
    paths = {}
    if not args.inputs_only:
        paths = json.loads((ROOT / "pathfm/manifest.json").read_text())["results"]
        assert len(paths) == 21
    records = []
    for source, info in panel.items():
        native = info["native"]
        fine = load_data(f"{source}_{native}m")
        n = len(fine["ids"])
        assert n == info["selected"] == len(np.unique(fine["ids"]))
        if source == "sense":
            assert (np.unique(fine["j"], return_counts=True)[1] == 11).all()
            assert len(np.unique(fine["trust"])) == 18
            assert (np.diff(fine["block"]) >= 0).all()
        for key, details in info["grids"].items():
            path = ROOT / "data" / (key + ".npz")
            assert digest(path) == details["sha256"]
            data = load_data(key)
            for name in ("ids", "dim", "window", "block", "se", "threshold"):
                np.testing.assert_array_equal(data[name], fine[name])
            stride = details["minutes"] // native
            assert details["minutes"] == native * stride
            h = int(data["horizon"])
            gap = int(data["gap"])
            assert h * details["minutes"] == 1440
            assert gap * details["minutes"] == (480 if source == "sense" else 0)
            for name in ("ctx", "y"):
                np.testing.assert_array_equal(data[name], fine[name][:, stride - 1 :: stride])
            assert data["ctx"].shape == (n, h * info["history_days"])
            _, days = blocks(data["ctx"], h, gap, data["threshold"])
            assert days.min() >= 28
            if paths:
                path = ROOT / "pathfm" / (key + ".npy")
                assert paths[key]["input_sha256"] == details["sha256"]
                assert digest(path) == paths[key]["output_sha256"]
                x = np.load(path, mmap_mode="r")
                assert x.shape == (n, 32, h) and x.dtype == np.float32
                assert np.isfinite(x).all()
            records.append(
                dict(
                    source=source,
                    key=key,
                    n=n,
                    horizon=h,
                    gap=gap,
                    observed_days_min=days.min(),
                    observed_days_median=np.median(days),
                    observed_days_max=days.max(),
                )
            )
    df = pd.DataFrame(records)
    assert len(df) == 21 and df.n.sum() == 4534
    assert df.drop_duplicates("source").n.sum() == 1727
    print(df.to_string(index=False))
    print(len(paths), "verified path archives")


if __name__ == "__main__":
    main()
