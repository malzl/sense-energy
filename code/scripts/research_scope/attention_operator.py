"""Scoped interventions on the final native temporal attention operation at forecast queries."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F


class TemporalIntervention:
    def __init__(self, family, model):
        self.family = family
        net = model.model if family in ("chronos2", "timestral") else model
        if family == "chronos2":
            layer = net.encoder.block[-1].layer[0].self_attention
            self.ps = net.chronos_config.input_patch_size
            self.extra = int(net.chronos_config.use_reg_token)
        elif family == "timestral":
            layer = [
                m for m in net.modules() if getattr(m, "is_time", False) and hasattr(m, "wQKV")
            ][-1]
            self.ps = model.patch_size
            self.extra = 0
        else:
            layer = [m for m in net.modules() if type(m).__name__ == "TimeSelfAttention"][-1]
            self.ps = model.patch_size
            self.extra = 0
        self.module = layer
        self.path = next(name for name, m in net.named_modules() if m is layer)
        self.project = layer.o if family == "chronos2" else layer.wO
        self.diagnostics = []

    @contextmanager
    def apply(self, starts, length, beta=0.0, mode="bias", audit=False, head_weights=None):
        raw = F.scaled_dot_product_attention
        active = False
        touched = 0
        patch_count = math.ceil(length / self.ps)
        pad = patch_count * self.ps - length
        side_gate = None

        def enter(mod, args):
            nonlocal active, side_gate
            active = True
            if audit and getattr(mod, "_gate", None) is not None:
                side_gate = mod._gate(args[0]).sigmoid()

        def leave(*args):
            nonlocal active
            active = False

        def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, **other):
            nonlocal touched
            kwargs = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **other)
            if scale is not None:
                kwargs["scale"] = scale
            if not active:
                return raw(q, k, v, **kwargs)
            b, heads, nq, d = q.shape
            nk = k.shape[-2]
            if self.family == "timestral" and nk == patch_count:
                return raw(q, k, v, **kwargs)  # standalone encoder part of two-stream attention
            if b != len(starts) or nk <= patch_count or dropout_p or is_causal:
                raise ValueError(
                    f"Unexpected {self.family} layout {q.shape=} {k.shape=} {is_causal=}"
                )
            if self.family == "t0gamma":
                lo, hi = patch_count - 1, nq - 1
            else:
                lo, hi = max(0, patch_count + self.extra - (nk - nq)), nq
            if not 0 <= lo < hi <= nq:
                raise ValueError("Forecast queries outside temporal mask")
            touched += 1
            device = q.device
            onset = torch.as_tensor(starts, device=device)[:, None] + pad
            # Include precisely the eligible context patches intersecting the 48 donor slots.
            t = torch.arange(nk, device=device)[None, :] * self.ps
            region = ((t < onset + 48) & (t + self.ps > onset) & (t < length + pad))[
                :, None, None, :
            ]
            qmask = torch.zeros((1, 1, nq, 1), device=device, dtype=torch.bool)
            qmask[:, :, lo:hi] = True
            if mode == "constant":
                region = torch.ones_like(region)
            must_inspect = audit or mode in ("top", "outside", "random", "learned", "measure")
            base = raw(q, k, v, **kwargs) if must_inspect or mode != "bias" or beta == 0 else None
            if must_inspect:
                logit = (q[:, :, lo:hi].float() @ k.float().transpose(-1, -2)) * (
                    scale if scale is not None else d**-0.5
                )
                if attn_mask is not None:
                    mask = attn_mask if attn_mask.shape[-2] == 1 else attn_mask[..., lo:hi, :]
                    if mask.dtype == torch.bool:
                        logit.masked_fill_(~mask, -torch.inf)
                    else:
                        logit = logit + mask.float()
                a = logit.softmax(-1)
                mass = (a * region).sum(-1)
                if not torch.isfinite(mass).all():
                    raise ValueError("Invalid native attention mask")
                if mode == "measure":
                    self.key_mass.append(a.mean(dim=(1, 2)).cpu().numpy())
                    return base
                if mode in ("top", "outside", "random", "learned"):
                    n = max(1, heads // 2)
                    if mode == "learned":
                        weights = head_weights.to(device)
                        g = weights[None, :, None, None]
                    else:
                        scores = mass if mode == "top" else a[..., :patch_count].sum(-1) - mass
                        if mode == "random":
                            ids = torch.randperm(
                                heads, generator=torch.Generator().manual_seed(7126)
                            )[:n].to(device)
                            chosen = ids[None, :, None].expand(b, n, hi - lo)
                        else:
                            chosen = scores.topk(n, dim=1).indices
                        g = torch.zeros_like(mass).scatter_(1, chosen, heads / n)[..., None]
                    if head_weights is not None and mode != "learned":
                        g = g * head_weights.to(device)[None, :, None, None]
                    z = base.clone()
                    z[:, :, lo:hi] = base[:, :, lo:hi] * g.to(base)
                    return z
            if mode == "bias" and beta == 0:
                return base
            change = qmask * region * float(beta)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    change = change.masked_fill(~attn_mask, -torch.inf)
                else:
                    change = attn_mask.float() + change
            kwargs["attn_mask"] = change.to(q.dtype)
            z = raw(q, k, v, **kwargs)
            if audit:
                observed = (logit + region * beta).softmax(-1)
                pp = (observed * region).sum(-1)
                expected = math.exp(beta) * mass / (1 - mass + math.exp(beta) * mass)
                v_in = ((a * region) @ v.float()) / mass[..., None].clamp_min(1.0e-10)
                v_out = ((a * ~region) @ v.float()) / (1 - mass[..., None]).clamp_min(1.0e-10)
                diff = (observed - a) @ v.float()
                identity = (expected - mass)[..., None] * (v_in - v_out)
                native = z[:, :, lo:hi].float() - base[:, :, lo:hi].float()
                projected = diff
                if side_gate is not None:
                    offset = side_gate.shape[1] - nq
                    g = (
                        side_gate[:, offset + lo : offset + hi]
                        .reshape(b, hi - lo, heads, d)
                        .transpose(1, 2)
                    )
                    projected = projected * g.float()
                W = self.project.weight.float().reshape(-1, heads, d)
                head_norm = torch.einsum("bhqd,ohd->bhqo", projected, W).norm(dim=-1).mean()
                self.diagnostics.append(
                    dict(
                        native_scale=scale if scale is not None else d**-0.5,
                        heads=heads,
                        forecast_queries=hi - lo,
                        keys=nk,
                        p=float(mass.mean()),
                        p_steered=float(pp.mean()),
                        mass_identity_max_abs=float((pp - expected).abs().max()),
                        output_identity_max_abs=float((diff - identity).abs().max()),
                        native_output_max_abs_error=float((native - diff).abs().max()),
                        projected_head_delta_norm=float(head_norm),
                    )
                )
            return z

        pre = self.module.register_forward_pre_hook(enter)
        post = self.module.register_forward_hook(leave)
        try:
            with patch.object(F, "scaled_dot_product_attention", sdpa):
                yield
            if touched == 0:
                raise ValueError(f"No forecasting SDPA call intercepted at {self.path}")
        finally:
            post.remove()
            pre.remove()
