"""A final-layer donor bias must preserve native masks, scaling and nonforecast queries."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

source = Path(__file__).parents[1] / "scripts/research_scope/attention_operator.py"
spec = importlib.util.spec_from_file_location("steering_operator", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TimeSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wO = nn.Linear(8, 8, bias=False)

    def forward(self, q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def test_gamma_forecast_query_and_native_mask():
    layer = TimeSelfAttention()
    model = nn.Sequential(layer)
    model.patch_size = 32
    op = module.TemporalIntervention("t0gamma", model)
    gen = torch.Generator().manual_seed(12)
    q, k, v = [torch.randn(1, 2, 6, 4, generator=gen) for _ in range(3)]
    mask = torch.ones(6, 6, dtype=torch.bool).tril()[None, None]
    mask[..., 0] = False
    base = layer(q, k, v, mask)
    # The first donor patch is masked; only the overlap with patch one may contribute.
    with op.apply(np.array([0]), 128, np.log(2), audit=True):
        actual = layer(q, k, v, mask)
    additive = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, -torch.inf)
    additive[..., 3:5, 1] += np.log(2)
    torch.testing.assert_close(actual, F.scaled_dot_product_attention(q, k, v, attn_mask=additive))
    torch.testing.assert_close(actual[:, :, :3], base[:, :, :3])
    assert op.diagnostics[0]["mass_identity_max_abs"] < 1.0e-5
    assert op.diagnostics[0]["output_identity_max_abs"] < 1.0e-5
    with op.apply(np.array([0]), 128, 0.0):
        torch.testing.assert_close(layer(q, k, v, mask), base, atol=0, rtol=0)


def test_operator_restores_function_after_failed_forecast():
    layer = TimeSelfAttention()
    model = nn.Sequential(layer)
    model.patch_size = 32
    op = module.TemporalIntervention("t0gamma", model)
    native = F.scaled_dot_product_attention
    with pytest.raises(RuntimeError, match="interrupted"), op.apply(np.array([0]), 128):
        raise RuntimeError("interrupted")
    assert F.scaled_dot_product_attention is native
    assert not layer._forward_hooks and not layer._forward_pre_hooks
