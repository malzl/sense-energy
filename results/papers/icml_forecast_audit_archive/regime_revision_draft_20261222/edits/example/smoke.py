"""Synthetic check of the library calls: window alignment, in-sample forecasts, scoring of a fitted model."""
import logging, os, warnings
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore"); logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
torch.set_num_threads(2)
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
import neuralforecast; print(neuralforecast.__version__)
rng = np.random.default_rng(0)
def series(uid, start, days):
    t = pd.date_range(start, periods=24 * days, freq="h"); y = 10 + 3 * np.sin(2 * np.pi * t.hour / 24) + rng.normal(size=len(t))
    return pd.DataFrame(dict(unique_id=uid, ds=t, y=y))
df = pd.concat([series("a|0", "2024-01-01", 40), series("a|1", "2024-03-01", 18), series("b|0", "2024-01-01", 40)])
seen = []
class Spy(NHITS):
    def training_step(self, batch, batch_idx):
        w, *_ , final, _, cols = self._create_windows(batch, step="train")
        y = w[..., 0, 0]; seen.append((w.shape, len(final))); return super().training_step(batch, batch_idx)
for step in (24, 1):
    nf = NeuralForecast(models=[NHITS(h=24, input_size=120, step_size=step, max_steps=60, scaler_type="standard", logger=False, enable_progress_bar=False, enable_checkpointing=False, enable_model_summary=False)], freq="h")
    nf.fit(df)
    ins = nf.predict_insample(step_size=12)
    print("spacing", step, ins.shape, ins.columns.tolist(), sorted(ins.cutoff.dt.hour.unique()))
    print(ins.groupby("unique_id").cutoff.agg(["min", "max", "nunique"]))
    cv = nf.cross_validation(df=df[df.unique_id == "a|0"], use_fitted=True, n_windows=None, test_size=30 * 24, step_size=12)
    m = ins[ins.unique_id == "a|0"].merge(cv, on=["unique_id", "ds", "cutoff"], suffixes=("", "_cv"))
    print("same forecasts from both calls:", len(m), float((m.NHITS - m.NHITS_cv).abs().max()))
