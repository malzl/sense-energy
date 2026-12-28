"""Compare the extrema kernel and its derivatives with plain PyTorch."""

import os

import numpy as np
import torch
from forecast import masks
from synthesis import Windows, grid, rank


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(729)
    for h in (5, 48, 288):
        x = torch.randn(3, h, 32, device="cuda", requires_grad=True)
        m = masks(h)
        win = Windows(m)
        pred = win.evaluate(x)
        rows = []
        for i, u in enumerate(m):
            z = x[:, np.flatnonzero(u)]
            a = z.diff(dim=1).abs().amax(1) if win.contig[i] else pred[:, i, 3] * 0
            rows.append(torch.stack([z.mean(1), z.amax(1), z.amin(1), a], 1))
        ref = torch.stack(rows, 1)
        w = torch.randn_like(pred)
        w[:, ~win.contig, 3] = 0
        torch.testing.assert_close(pred * w, ref * w, rtol=1e-5, atol=1e-6)
        g1 = torch.autograd.grad((pred * w).sum(), x, retain_graph=True)[0]
        g2 = torch.autograd.grad((ref * w).sum(), x)[0]
        torch.testing.assert_close(g1, g2, rtol=1e-5, atol=2e-5)
        z = grid(x.detach(), np.linspace(0.01, 0.99, 32))
        torch.testing.assert_close(rank(z, x).sort(-1)[0], z, rtol=0, atol=0)
        print(h, len(m), float((g1 - g2).abs().max()), flush=True)


if __name__ == "__main__":
    main()
