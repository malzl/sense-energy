"""TimesFM 2.5 as a trainable function: histories with NaN in, nine deciles for 128 steps out.

The package decodes under no_grad and with caches. This repeats its first decoding step with gradients.
`python timesfm25.py` compares both on synthetic series (CPU is enough).
"""

import os
from pathlib import Path

import torch
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module
from timesfm.torch import util

SNAP = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")) / "models--google--timesfm-2.5-200m-pytorch/snapshots/1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
PATCH = 32


def build():
    net = TimesFM_2p5_200M_torch_module()
    net.load_checkpoint(str(SNAP / "model.safetensors"))
    print("TimesFM 2.5", sum(p.numel() for p in net.parameters()), "parameters")
    return net


def deciles(net, h):
    """h: (batch, length) with NaN for missing readings, aligned right. Returns (batch, 9, 128)."""
    b, n = h.shape
    if n % PATCH:
        h = torch.nn.functional.pad(h, (PATCH - n % PATCH, 0), value=torch.nan)
    x = h.view(b, -1, PATCH)
    mask = x.isnan()
    x = x.nan_to_num()
    count = mu = sigma = x.new_zeros(b)
    m, s = [], []
    for i in range(x.shape[1]):
        (count, mu, sigma), _ = util.update_running_stats(count, mu, sigma, x[:, i], mask[:, i])
        m.append(mu)
        s.append(sigma)
    m, s = torch.stack(m, 1), torch.stack(s, 1)
    z = torch.where(mask, 0.0, util.revin(x, m, s, reverse=False))
    (_, _, out, _), _ = net(z, mask, None)
    q = util.revin(out[:, -1:], m[:, -1:], s[:, -1:], reverse=True).view(b, 128, 10)
    return q[..., 1:].transpose(1, 2).float()


def check():
    net = build().eval()
    torch.manual_seed(1)
    x = (torch.randn(4, 352).cumsum(1) * 0.1 + 5) * torch.tensor([1.0, 10, 100, 0.1])[:, None]
    for known in (336, 344, 352):
        h = x[:, :known]
        with torch.no_grad():
            ours = deciles(net, torch.nn.functional.pad(h, (352 - known, 0), value=torch.nan))
        ref = net.forecast_naive(64, list(h.numpy()))
        ref = torch.stack([torch.as_tensor(r) for r in ref])[:, :, 1:].transpose(1, 2)
        print(known, "largest relative difference", ((ours[:, :, :64] - ref).abs() / ref.abs()).max().item())
        torch.testing.assert_close(ours[:, :, :64], ref, rtol=1e-3, atol=1e-3)
    loss = deciles(net, x)[:, :, :24].abs().mean()
    loss.backward()
    g = [p.grad is not None and bool(p.grad.abs().sum() > 0) for p in net.parameters()]
    print("parameters with gradient", sum(g), "of", len(g))


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
