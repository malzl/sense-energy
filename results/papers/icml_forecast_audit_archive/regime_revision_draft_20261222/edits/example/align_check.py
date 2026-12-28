"""Does predict_insample(step_size=12) equal predict() on the readings up to the same hour? Synthetic series."""
import logging, warnings
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
for n in ("pytorch_lightning", "lightning", "lightning.pytorch"): logging.getLogger(n).setLevel(logging.ERROR)
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
torch.set_num_threads(2)
rng = np.random.default_rng(3)
hours = 24 * 60
t = np.arange(hours)
df = pd.concat([pd.DataFrame(dict(unique_id=str(k), ds=pd.date_range("2004-01-01", periods=hours, freq="h"),
     y=10 + k + 3 * np.sin(2 * np.pi * (t + 3 * k) / 24) + rng.normal(0, 0.6, hours))) for k in range(2)])
for scaler in ("robust", None):
    m = NHITS(h=24, input_size=48, step_size=24, max_steps=60, scaler_type=scaler, logger=False, enable_progress_bar=False, enable_checkpointing=False, enable_model_summary=False)
    nf = NeuralForecast(models=[m], freq="h")
    nf.fit(df=df)
    ins = nf.predict_insample(step_size=12)
    worst = 0.0
    for day, hour in ((20, 0), (20, 12), (41, 0), (41, 12)):
        issue = pd.Timestamp("2004-01-01") + pd.Timedelta(days=day, hours=hour)
        own = nf.predict(df=df[df.ds < issue])  # sees only the readings before the hour of issue
        q = ins[ins.cutoff == issue - pd.Timedelta(hours=1)]
        j = own.merge(q, on=["unique_id", "ds"], suffixes=("_own", "_ins"))
        assert len(j) == 48 and j.ds.min() == issue, (len(j), j.ds.min(), issue)
        worst = max(worst, (j.NHITS_own - j.NHITS_ins).abs().max())
    print("scaler", scaler, "largest difference", worst)
