"""Adapt pre-trained decile forecasts to the same day and two issue times."""

import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_views"))
import transfer as tr

OUT = Path(__file__).resolve().parents[4] / "results/experiments/icml_comparison/families"
ROOT = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
T0 = "models--theforecastingcompany--t0-gamma/snapshots/fef67abad3eed4f227c7b536a6e8ee4e9ab1080d"
T3 = "models--google--timesfm-3.0-pytorch/snapshots/297aa8f81ab7e152fa70c00de64e2da596d50572"
LEVELS = [i / 10 for i in range(1, 10)]


def prepare(name=None):
    tr.prepare()
    torch.cuda.set_per_process_memory_fraction(0.52 if name == "t3" else 0.26)
    torch.manual_seed(3918)
    OUT.mkdir(exist_ok=True, parents=True)


def context(x):
    return torch.stack([F.pad(x[:, :i], (352 - i, 0), value=float("nan")) for i in (336, 351)], 1)


class Model:
    def __init__(self, name, device="cuda"):
        self.name = name
        if name == "t3":
            import timesfm3

            self.api = timesfm3.TimesFM3Forecaster.from_pretrained(
                str(ROOT / T3), device=device, local_files_only=True
            )
            self.net = self.api.model
        elif name == "t0":
            # Use installed tfc-t0 or an existing uv package cache if the optional extras live there.
            import importlib.util

            for pkg in ["t0", "jaxtyping", "rotary_embedding_torch", "einops"]:
                if importlib.util.find_spec(pkg) is None:
                    paths = list(
                        (Path.home() / ".cache/uv/archive-v0").glob("*/" + pkg + "/__init__.py")
                    )
                    if len(paths) == 1:
                        sys.path.insert(0, str(paths[0].parents[1]))
            from t0 import T0Forecaster
            from t0.data import TimeSeries

            self.series = TimeSeries
            self.net = T0Forecaster.from_pretrained(str(ROOT / T0), local_files_only=True).to(
                device
            )
            assert np.allclose(self.net.config.quantile_levels[2:20:2], LEVELS)
        else:
            raise ValueError(name)
        self.net.eval()
        print(name, sum(p.numel() for p in self.net.parameters()), "weights")

    def __call__(self, h):
        if self.name == "t3":
            return (
                type(self.net)
                .decode.__wrapped__(
                    self.net, target=h.nan_to_num()[:, None, :], mask=h.isnan(), horizon=64
                )[:, 0]
                .float()
            )
        mask = F.pad(h.isnan().to(torch.int8), (0, 64), value=4)
        padded = mask == 1
        series = self.series(
            F.pad(h.nan_to_num(), (0, 64)),
            mask,
            torch.where(padded, -1, torch.arange(len(h), device=h.device)[:, None]),
            -padded.long(),
        )
        return self.net._predict_step(series, 64)[:, :, 2:20:2].float()

    @torch.no_grad()
    def check(self):
        # Synthetic signals with distinct scales, tested against the original public forecasts.
        x = (torch.randn((8, 399), device="cuda") * 0.1 + 2) * torch.arange(1, 9, device="cuda")[
            :, None
        ]
        ctx = context(x)
        for k, history in enumerate([336, 351]):
            h = x[:, :history]
            horizon = 399 - history
            if self.name == "t3":
                q = list(
                    self.api.predict_batch(
                        list(h.cpu().numpy()), horizon=horizon, return_quantiles=True
                    )
                )
                official = torch.tensor(np.stack([o.quantiles for o in q]), device="cuda").reshape(
                    8, horizon, 9
                )
            else:
                official = self.net.predict(h, horizon=horizon, quantile_levels=LEVELS).quantiles
            ours = self(ctx[:, k])[:, :horizon].sort(-1).values
            print(history, "max absolute deviation", (official - ours).abs().max().item())
            torch.testing.assert_close(official.float(), ours, rtol=3e-5, atol=5e-5)
        h = ctx[torch.arange(8), torch.arange(8) % 2]
        q = self(h)
        h[1:] = torch.randn_like(h[1:])
        torch.testing.assert_close(q[0], self(h)[0], rtol=1e-5, atol=1e-5)
        print("batch isolation passed")


if __name__ == "__main__":
    prepare(sys.argv[1])
    m = Model(sys.argv[1])
    m.check()
    m.net.train()
    h = context(torch.randn(128, 399, device="cuda"))[:, 0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(h)
    out.abs().mean().backward()
    grads = [p.grad for p in m.net.parameters() if p.grad is not None]
    norm = torch.stack([p.norm() for p in grads]).norm().item()
    print(out.shape, len(grads), norm, torch.cuda.max_memory_allocated() / 1e9)
    assert np.isfinite(norm) and norm > 0
