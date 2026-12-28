"""Small gradient and exact isolation tests. No scores from this check enter the comparisons."""

import sys

import numpy as np
import torch
from direct import dataset, fast_score, getmodel, learn, masks, setup, verify

setup()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    family = sys.argv[1]
    d = dataset("epf", 21)
    d["n"] = 192
    for k in ("site", "day", "group", "fold", "scale", "X"):
        d[k] = d[k][:384]
    d["fold"] = np.repeat([0, 1, 2], [192, 96, 96])
    model = getmodel(family)
    print(family, "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad))
    verify(model, d, family)
    loss = learn(model, d, family, "12", masks(d, 2, "mask"), 2, 1e-5, 32)
    print("losses", loss, "GB", round(torch.cuda.max_memory_reserved() / 1e9, 2))
    fast_score(model, d, ["12", "1", ""], bs=48)
    print("training and inference passed")
