"""CPU throughput and cross-backend numerical diagnostic on one previously completed batch."""

from reissue import *
import time
import torch

torch.set_num_threads(12)
from chronos import Chronos3Pipeline

model = Chronos3Pipeline.from_pretrained(
    str(base.snapshot("large")), device_map="cpu", dtype=torch.bfloat16
)
n, item, scales = instances("test")
i = 256
for k in (1, 2):
    beg = time.monotonic()
    with torch.inference_mode():
        out, _ = model.predict_quantiles(
            [item(j, 32768) for j in range(i, i + k)],
            prediction_length=8,
            quantile_levels=probs,
            batch_size=k * 3,
            cross_learning=False,
            context_length=32768,
            symmetric_averaging=False,
            trend_differencing=False,
            context_upsampling=False,
        )
    elapsed = time.monotonic() - beg
    cpu = (
        np.stack([v[0].float().cpu().numpy()[[1, 3, 7]] for v in out])
        / scales[i : i + k, None, None]
    )
    gpu = np.load(Path(os.environ["RUN_CACHE"]) / "large_test_32768" / "000256.npy")[:k]
    print(
        "seconds",
        elapsed / k,
        "mean abs difference",
        np.abs(cpu - gpu).mean(),
        "max difference",
        np.abs(cpu - gpu).max(),
    )
