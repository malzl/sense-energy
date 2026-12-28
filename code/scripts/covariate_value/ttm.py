"""Granite TTM R2. Native exogenous and quantile heads added to the pretrained point forecaster.
Train on local CPUs only. All candidates use the same head architecture and target batches.
"""

import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from data import OUT, dataset
from direct import masks, subsample
from pilot import LEVELS, WEIGHTS, save
from safetensors.torch import load_file

ROOT = Path("/tmp/sense-icml27-ttm")
sys.path.insert(0, str(ROOT / "packages"))
from tsfm_public import TinyTimeMixerConfig, TinyTimeMixerForPrediction  # noqa: E402

torch.set_num_threads(int(os.environ.get("TTM_THREADS", 2)))
torch.set_num_interop_threads(1)
levels = torch.tensor(LEVELS, dtype=torch.float32)
weights = torch.tensor(WEIGHTS, dtype=torch.float32)


def make_net(k, h, seed):
    torch.manual_seed(seed + 157)
    config = TinyTimeMixerConfig.from_json_file(str(ROOT / "model/config.json"))
    config.num_input_channels = k + 1
    config.prediction_channel_indices = [0]
    config.exogenous_channel_indices = list(range(1, k + 1))
    config.enable_forecast_channel_mixing = True
    config.multi_quantile_head = True
    config.quantile_levels = LEVELS.tolist()
    config.prediction_filter_length = h
    assert config.mode == config.decoder_mode == "common_channel"
    m = TinyTimeMixerForPrediction(config).cpu()
    state = load_file(ROOT / "model/model.safetensors")
    r = m.load_state_dict(state, strict=False)
    assert not r.unexpected_keys and all(
        j.startswith(("multi_quantile_head_block.", "head.fcm_block.")) for j in r.missing_keys
    )
    # Start with ordered standard-normal offsets on the normalised scale.
    q = m.multi_quantile_head_block.pw2
    offsets = torch.special.ndtri(levels)
    diffs = offsets[11:] - offsets[10:-1]
    with torch.no_grad():
        q.weight.zero_()
        q.bias.copy_(torch.cat([torch.zeros(1), torch.log(torch.expm1(diffs)).repeat(2)]))
    return m


def prepare(d):
    x = torch.tensor(d["X"])
    ctx = d["ctx"]
    baseline = x[:, :, :ctx]
    mean = baseline.mean(-1, keepdim=True)
    sd = baseline.std(-1, unbiased=False, keepdim=True)
    eps = torch.clamp(sd[: d["n"]].mean(0, keepdim=True) * 0.05, min=1.0e-5)
    sd = torch.maximum(sd, eps)
    z = (x - mean) / sd
    z[:, 1:] = z[:, 1:].clamp(-8, 8)
    z = z.transpose(1, 2).contiguous()
    padded = torch.nn.functional.pad(z[:, :ctx, :], (0, 0, 512 - ctx, 0))
    actual = z[:, ctx:, 0].clone()
    future = z[:, ctx:, :].clone()
    future[:, :, 0] = 0
    return padded, future, actual, 100 * sd[:, 0, 0] / torch.from_numpy(d["scale"]), ctx


def block(cache, sub, channels, bit):
    x, f, y, scale, ctx = cache
    col = [0] + list(map(int, channels))
    past = x[sub][:, :, col].clone()
    fut = f[sub][:, :, col].clone()
    past[:, :, 1:] *= bit[:, None, :]
    fut[:, :, 1:] *= bit[:, None, :]
    obs = torch.zeros_like(past, dtype=torch.bool)
    obs[:, -ctx:] = True
    return past, fut, obs, y[sub], scale[sub]


def encode(m, past, obs):
    # This checkpoint processes each channel independently before the forecast head.
    # Only the target representation is used by the head. Verify this against the native call.
    e = m.backbone(past_values=past[:, :, :1], past_observed_mask=obs[:, :, :1], return_dict=True)
    h, _ = m.decoder(
        hidden_state=e.last_hidden_state,
        patch_input=e.patch_input,
        output_hidden_states=False,
        static_categorical_values=None,
    )
    return h, e.loc, e.scale


def quant(m, encoded, past, fut):
    h, loc, scale = encoded
    pred = m.head(h, past_values=past, future_values=fut)
    raw = m.multi_quantile_head_block(pred, decoder_hidden_state=h)
    return (raw * scale.unsqueeze(1) + loc.unsqueeze(1)).squeeze(-1)


def crps(pred, y):
    err = y[:, None] - pred
    return 2 * ((levels[:, None] * err + (-err).clamp(min=0)).mean(-1) * weights).sum(-1)


@torch.no_grad()
def verify(m, cache, channels):
    m.eval()
    past, fut, obs, y, sc = block(cache, slice(0, 4), channels, torch.ones(4, len(channels)))
    pred = quant(m, encode(m, past, obs), past, fut)
    ref = m(
        past_values=past, past_observed_mask=obs, future_values=fut, return_loss=False
    ).quantile_outputs.squeeze(-1)
    torch.testing.assert_close(pred, ref, rtol=1e-4, atol=2e-5)
    fut[:, :, 0] = y + 100
    torch.testing.assert_close(pred, quant(m, encode(m, past, obs), past, fut))
    assert torch.all(pred[:, 1:] >= pred[:, :-1])
    print("TTM checks", pred.shape, (ref - pred).abs().max().item(), flush=True)


def learn(m, cache, channels, bit, seed, max_ep, checkpoints, redraw=None):
    bit = torch.from_numpy(bit).float()
    n = len(bit)
    head = []
    body = []
    for name, p in m.named_parameters():
        (
            head if name.startswith(("head.fcm_block.", "multi_quantile_head_block.")) else body
        ).append(p)
    opt = torch.optim.AdamW(
        [dict(params=head, lr=2e-3), dict(params=body, lr=1e-4)], weight_decay=0.01
    )
    gen = torch.Generator().manual_seed(seed + 12787)
    for ep in range(1, max_ep + 1):
        if redraw is not None:
            bit = torch.from_numpy(redraw[ep - 1]).float()
        m.train()
        for sub in torch.randperm(n, generator=gen).split(64):
            past, fut, obs, y, _ = block(cache, sub, channels, bit[sub])
            opt.zero_grad(set_to_none=True)
            pred = quant(m, encode(m, past, obs), past, fut)
            loss = crps(pred, y).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if ep in checkpoints:
            yield ep


@torch.no_grad()
def evaluate(m, cache, d, channels, kind):
    m.eval()
    k = len(channels)
    if kind.startswith(("r", "z")):
        c = channels[0 if kind[0] == "r" else 1]
        arms = [channels, channels.replace(c, "")]
    elif kind == "1" * k or kind.startswith("mask") or kind == "each":
        arms = (
            [channels]
            + [channels.replace(c, "") for c in channels]
            + [channels.replace("2", a) for a in "37"]
            + [""]
        )
    else:
        arms = ["".join(c for c, b in zip(channels, kind, strict=True) if b == "1")]
    scores = {s: [] for s in dict.fromkeys(arms)}
    for sub in torch.arange(len(cache[0])).split(128):
        b = len(sub)
        past, fut, obs, y, sc = block(cache, sub, channels, torch.ones(b, k))
        encoded = encode(m, past, obs)
        for arm in scores:
            use = torch.tensor([[int(c in arm) for c in channels]], dtype=torch.float32).repeat(
                b, 1
            )
            remap = channels
            if "3" in arm or "7" in arm:
                use[:, channels.index("2")] = 1
                remap = channels.replace("2", "3" if "3" in arm else "7")
            pp, ff, _, _, _ = block(cache, sub, remap, use)
            pr = quant(m, encoded, pp, ff)
            scores[arm].append(crps(pr, y) * sc)
    ans = {"c" + arm: torch.cat(arr).numpy() for arm, arr in scores.items()}
    for key, v in ans.items():
        assert np.isfinite(v).all()
        print(key, [round(float(v[d["fold"] == f].mean()), 5) for f in range(3)], flush=True)
    return ans


def run(ds, seed, channels, kinds, budget):
    d = subsample(dataset(ds, seed), budget)
    cache = prepare(d)
    print(ds, np.bincount(d["fold"]), flush=True)
    for kind in kinds:
        st = time.monotonic()
        checks = [4, 16]

        def output(ep, kind=kind):
            return OUT / f"{ds}_{seed}_ttm_direct_{channels}_{kind}_{ep}_1e-4_{budget}.npz"

        if all(output(ep).exists() for ep in checks):
            continue
        model = make_net(len(channels), cache[1].size(1), seed)
        verify(model, cache, channels)
        redraw = None
        if kind == "each":
            redraw = np.stack(
                [
                    masks(dict(d, seed=seed + i * 100000), len(channels), "mask")
                    for i in range(max(checks))
                ]
            )
            bit = redraw[0]
        else:
            bit = masks(d, len(channels), kind)
        for ep in learn(model, cache, channels, bit, seed, max(checks), checks, redraw):
            if output(ep).exists():
                continue
            scores = evaluate(model, cache, d, channels, kind)
            save(
                output(ep),
                d,
                np.full(d["n"], ep),
                scores,
                mask=bit if redraw is None else redraw[:ep],
            )
            print(output(ep).name, "seconds", round(time.monotonic() - st, 2), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    for job in sys.argv[1:]:
        ds, seed, channels, kinds, budget = job.split(":")
        run(ds, int(seed), channels, kinds.split(","), int(budget))
