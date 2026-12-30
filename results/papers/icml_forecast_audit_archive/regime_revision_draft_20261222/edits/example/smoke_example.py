"""Smoke test of library_example.py on made-up series (no load data)."""
import logging, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
for name in ("pytorch_lightning", "lightning", "lightning.pytorch", "ray"): logging.getLogger(name).setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "code/scripts/icml_comparison/practice"))
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
import library_example as e
rng = np.random.default_rng(0)
hours = np.arange(e.LAST * 24 + 12)
y = np.stack([50 + 10 * np.sin(2 * np.pi * (hours % 24) / 24 + z) + np.convolve(rng.normal(size=len(hours) + 47), np.ones(48) / 7, "valid") for z in range(8)])
data = y, pd.Timestamp("2004-01-01")
what = sys.argv[1]
t = time.time()
if what == "fit":
    config = dict(input_size=48, step_size=24, n_pool_kernel_size=[2, 2, 1], n_freq_downsample=[24, 12, 1], learning_rate=1e-3, scaler_type="robust", max_steps=20.0, batch_size=32, windows_batch_size=256, random_seed=3)
    for spacing in (24, 1):
        r = e.fit(config, 1, spacing, data=data, folds=range(2))
        print(spacing, r.groupby(["fold", "part"]).agg(n=("early", "size"), days=("day", "nunique"), first=("day", "min"), last=("day", "max"), early=("early", "mean"), late=("late", "mean")).round(2))
        assert not r.duplicated(["part", "fold", "zone", "day"]).any()
        block, group = e.blocks(1)
        for fold in range(2):
            train, held = e.split(group, fold)
            i, o = (set(r.day[(r.part == p) & (r.fold == fold)]) for p in ("in", "out"))
            print("fold", fold, "held", len(held), "scored", len(o), "in", len(i), "of", len(train), "nearest", min(abs(a - b) for a in i for b in o))
            assert not i & o and o <= set(held) and i <= set(train)
else:
    found = e.search(1, cpus=4, trials=2, data=data)
    print(found)
print("seconds", round(time.time() - t))
