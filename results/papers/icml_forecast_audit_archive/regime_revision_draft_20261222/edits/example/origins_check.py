"""Which origins does each spacing train and validate at? The series carries its own hour of day as its value."""
import logging, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
for n in ("pytorch_lightning", "lightning", "lightning.pytorch"): logging.getLogger(n).setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "code/scripts/icml_comparison/practice"))
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
import library_example as e
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
y = np.tile(np.arange(e.LAST * 24 + 12) % 24, (8, 1)).astype(float) + 100
start = pd.Timestamp("2004-01-01")
_, group = e.blocks(3)
train, _ = e.split(group, 0)
df = pd.concat([e.frame(y, start, a, b) for a, b in e.runs(train) if b - a > e.HISTORY])
print("segments", [(int(a), int(b)) for a, b in e.runs(train)])
for size in (24, 120):
    for spacing in (24, 1):
        seen = {"train": [], "val": []}
        model = NHITS(h=24, input_size=size, step_size=spacing, max_steps=6, val_check_steps=3, batch_size=32, windows_batch_size=256, **e.QUIET)
        inner = model._create_windows
        def spy(batch, step, inner=inner, seen=seen, size=size):
            out = inner(batch, step=step)
            if step in seen:
                w, final = out[0], out[3]
                flat = w.reshape(-1, *w.shape[2:])[final]  # windows x hours x columns x 1
                seen[step].append(flat[:, size, batch["y_idx"], 0].round().long() - 100)
            return out
        model._create_windows = spy
        nf = NeuralForecast(models=[model], freq="h")
        nf.fitted = False
        import copy
        nf.models = [model]
        nf.fit(df=df, val_size=48)
        for k, v in seen.items():
            h = torch.cat(v) if v else torch.tensor([])
            hours, n = torch.unique(h, return_counts=True)
            print(f"input {size:3d} spacing {spacing:2d} {k:5s} first hour of the target:", dict(zip(hours.tolist(), n.tolist())) if len(hours) < 4 else f"{len(hours)} different hours, {int(n.min())} to {int(n.max())} windows each")
