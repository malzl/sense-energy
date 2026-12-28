"""Count violations of survival monotonicity at four hours."""

import sys

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, load
from fit import predict
from score import SEEDS, from_span

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
stats = []
domains = sys.argv[1:] or ["redset", "nhs", "electricity"]
filename = "coherence.csv" if "nhs" in domains else "coherence_public.csv"
for domain in domains:
    xt = load(domain, "test", "x")
    meta = pd.read_csv(LOCAL / domain / "test" / "index.csv")
    for seed in SEEDS:
        for kind in ["nested", "separate"]:
            p = predict(domain, kind, seed, 100, xt)
            s = from_span(p, 8)
            a = np.diff(s, axis=1)
            if kind == "nested":
                assert np.max(a) < 1.0e-5
            m = a.max(axis=(1, 2))
            scores = pd.DataFrame(
                dict(
                    any_1pp=100 * (m > 0.01),
                    any_5pp=100 * (m > 0.05),
                    mean_max=100 * np.maximum(m, 0),
                    bins_1pp=100 * (a > 0.01).mean((1, 2)),
                )
            )
            v = scores.groupby(meta.j).mean().mean()
            stats.append(dict(domain=domain, seed=seed, kind=kind, **v.to_dict()))
    pd.DataFrame(stats).to_csv(OUT / filename, index=False)
    print(
        domain,
        pd.DataFrame(stats)
        .query("domain==@domain and kind=='separate'")
        .mean(numeric_only=True)
        .to_dict(),
        flush=True,
    )
