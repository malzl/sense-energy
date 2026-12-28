"""Control for instability of the direct regression. Use matched single initialisations."""

import numpy as np
import torch
from matched import check, direct_targets, fit
from spans import load_data, log
from substitution import fit_once

if __name__ == "__main__":
    torch.set_num_threads(3)
    x, y, dev, _ = load_data(True)
    xt, yt, meta, bag = load_data(False)
    direct = fit(x, direct_targets(y), xt, 413, "logits")
    predictor = fit_once(x, y, 413)
    span = np.concatenate([predictor(z) for z in xt.split(256)])
    check({"direct": direct, "span": span}, meta, bag, "paired_nested.csv")
    log("finished")
