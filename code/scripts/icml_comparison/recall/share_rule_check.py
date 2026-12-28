"""Check the aggregate comparisons and input alignment without training a model."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos.chronos_bolt import Patch
from share_rule import OUT


def check_scores():
    all_rows = pd.read_csv(OUT / "means.csv").query("share!=50")
    assert len(all_rows) == 70
    g = pd.read_csv(OUT / "single.csv").query("share!=50")
    assert len(g) == 250 and g.fold.nunique() == 5
    for df, x_col, y_col in [(all_rows, "x", "other_data"), (g, "xs", "single50")]:
        for source in ["sense", "uci"]:
            src = df[df.data != source]
            dst = df[df.data == source]
            coeff = np.linalg.lstsq(src[[x_col]], src.measured, rcond=None)[0][0]
            np.testing.assert_allclose(coeff * dst[x_col], dst[y_col], atol=1.0e-9)
    s = g.share / 100
    eq = 100 * (1 - (g.b + g.h) / (g.a + g.c))
    weighted = 100 * (1 - (s * g.b + (1 - s) * g.h) / (s * g.a + (1 - s) * g.c))
    np.testing.assert_allclose(eq - weighted, g.Psingle, atol=1e-10)
    p = abs(g.Psingle - g.measured)
    r = abs(g.single50 - g.measured)
    group = [g.data, g.comparison, g.epoch, g.share]
    assert (p.groupby(group).size() == 5).all()
    assert ((p - r).groupby(group).mean() < 0).sum() == 41
    np.testing.assert_allclose([p.mean(), r.mean()], [1.461216, 2.598822], atol=1e-6)
    print("Matched absolute errors by dataset")
    print(pd.DataFrame({"means": p, "rule": r}).groupby(g.data).mean().round(2))


def check_alignment():
    config = Path(os.environ.get("BOLT_TINY", "/tmp/sense-icml27-bolt")) / "config.json"
    cfg = json.loads(config.read_text())["chronos_config"]
    patch = Patch(cfg["input_patch_size"], cfg["input_patch_stride"])

    def index(a):
        t = patch(a)[0]
        return {
            int(t[i, j].item()): (i - t.size(0), j) for i, j in torch.isfinite(t).nonzero().tolist()
        }

    z = torch.arange(336.0).unsqueeze(0)
    orig = index(z)
    for cut in range(16):
        pos = index(z[:, cut:])
        assert all(orig[k] == v for k, v in pos.items())
    for shift in [0, 1, 8, 15, 16, 17, 32]:
        pos = index(torch.arange(336.0 + shift).unsqueeze(0))
        n = sum(orig[k][1] == pos[k][1] for k in orig)
        assert n == (0 if shift % 16 else 336)
        print("Shift", shift, n, "of 336 within-patch indices unchanged")


if __name__ == "__main__":
    check_scores()
    check_alignment()
