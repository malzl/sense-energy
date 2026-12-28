"""Count series where reuse understates the benefit of a midnight forecast.

Run after the five folds at 70% and 90% earlier forecasts. By default this
reconstructs the Portuguese rows of tables/site_counts.csv. Only counts
across series are written. No individual scores leave the calculation.
"""

import argparse
import csv

import numpy as np

from inputs import DEST


def counts(source, share):
    reused = withheld = site = day = appearances = None
    for seed in range(840, 845):
        with np.load(DEST / f"grid_{source}_tiny_{seed}_{share}.npz") as f:
            assert f["share"].item() == share
            losses, train = f["cr_16"], f["train"]
            if site is None:
                site, day = f["site"], f["day"]
                reused = np.zeros_like(losses, dtype=float)
                withheld = np.zeros_like(reused)
                appearances = np.zeros(len(site), dtype=int)
            np.testing.assert_array_equal(f["site"], site)
            np.testing.assert_array_equal(f["day"], day)
            assert losses.shape == (len(site), 2, 2) and np.isfinite(losses).all()
            assert train.dtype == bool and train.shape == (len(site),)
            reused[train] += losses[train] / 4
            withheld[~train] += losses[~train]
            appearances += train
    assert np.all(appearances == 4)
    # For each series, pool CRPS over exactly the same dates for both fits.
    # A larger midnight-to-early ratio implies a smaller relative reduction.
    lower = higher = 0
    series = np.unique(site)
    for i in series:
        early_r, midnight_r = reused[site == i].mean(axis=(0, 1))
        early_w, midnight_w = withheld[site == i].mean(axis=(0, 1))
        assert early_r > 0 and early_w > 0
        ratio_r, ratio_w = midnight_r / early_r, midnight_w / early_w
        lower += int(ratio_r > ratio_w)
        higher += int(ratio_r < ratio_w)
    return source, share, len(series), lower, higher, len(series) - lower - higher


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical", action="store_true", help="Requires authorised local data")
    sources = ["uci", "sense"] if parser.parse_args().clinical else ["uci"]
    rows = [counts(source, share) for source in sources for share in (70, 90)]
    with (DEST / "site_counts.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["data", "share", "series", "understates", "overstates", "ties"])
        writer.writerows(rows)
