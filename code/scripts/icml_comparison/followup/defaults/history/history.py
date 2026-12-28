"""Chronos-2 history lengths under the library sampler. See README for the two comparisons."""

import argparse
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from chronos.chronos2 import Chronos2Model, Chronos2Pipeline
from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
from transformers import TrainerCallback, set_seed

HERE = Path(__file__).resolve().parent
PROJECT = next((p for p in HERE.parents if (p / "code/scripts/icml_comparison").exists()), None)
LOCAL = PROJECT / "results/experiments/icml_comparison" if PROJECT else None
REPL = next((p for p in [HERE, *HERE.parents] if (p / "inputs.py").exists()), HERE)
DEFAULT_OUT = LOCAL / "followup/defaults/history" if LOCAL else REPL / "outputs/history"
CHECKPOINT = "29ec3766d36d6f73f0696f85560a422f50e8498c"
CACHE = Path.home() / ".cache/huggingface/hub/models--amazon--chronos-2/snapshots" / CHECKPOINT
LENGTHS = (96, 336, 2048)
HORIZON, GAP, BATCH = 63, 15, 32
YEAR = 364 * 48  # Same site, weekday and time of day.


def panel(source):
    if LOCAL and (path := LOCAL / "overlap" / f"{source}.npz").is_file():
        with np.load(path, allow_pickle=False) as d:
            return {k: d[k] for k in ("x", "g", "scale", "ends", "j", "origin")}
    if source != "uci":
        raise FileNotFoundError("SENSE requires licensed local inputs.")
    sys.path.insert(0, str(REPL))
    from sampling import read

    return read("uci")


def period(d):
    # forward.ordered uses the first forecast at 16:30 with 336 prior half hours,
    # then a last target nine days before the first day of later evaluation.
    cut = (int(d["ends"][0]) + GAP) // 48
    return cut, (cut - 365) * 48 - GAP - 336, (cut - 8) * 48


@contextmanager
def observe(draws):
    """Record the split drawn inside each real library call. Do not draw again."""
    original = Chronos2Dataset._construct_slice
    randint = np.random.randint

    def trace(ds, input_idx):
        assert ds.mode == DatasetMode.TRAIN and ds.min_past == 1
        series = ds.inputs[input_idx]["context"]
        split = []

        def observe_draw(low, high):
            assert low == 1 and high == series.shape[-1] - HORIZON + 1
            split.append(randint(low, high))
            return split[-1]

        with patch.object(np.random, "randint", observe_draw):
            result = original(ds, input_idx)
        (k,) = split
        context, future, _, n = result
        assert n == 1 and context.shape == (1, min(k, LENGTHS[-1]))
        assert torch.allclose(future, series[:, k:k + HORIZON], equal_nan=True, atol=0, rtol=0)
        draws.append((input_idx, k))
        return result

    with patch.object(Chronos2Dataset, "_construct_slice", trace):
        yield


class CheckFit(TrainerCallback):
    def __init__(self, draws, expected):
        self.draws = draws
        self.expected = expected

    def on_train_begin(self, args, state, control, model, **kwargs):
        trainable = [v for k, v in model.named_parameters() if v.requires_grad and "lora_" in k]
        assert len(trainable) and sum(p.requires_grad for p in model.parameters()) == len(trainable)
        assert args.dataloader_num_workers == 0 and args.gradient_accumulation_steps == 1
        counts = model.get_nb_trainable_parameters()
        print("Trainable and total parameters", counts, flush=True)
        if self.expected:
            assert counts == (1_206_912, 120_684_576) and len(trainable) == 194

    def on_step_end(self, args, state, control, **kwargs):
        assert len(self.draws) == state.global_step * BATCH

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "grad_norm", "train_loss"):
            if logs and key in logs:
                assert np.isfinite(logs[key]), (state.global_step, key, logs[key])


def fit(pipe, train, steps, seed, folder, expected=True):
    import peft  # Fail explicitly if the library would fall back to full fine-tuning.

    set_seed(seed)
    trace = []
    with tempfile.TemporaryDirectory(dir=folder) as temp, observe(trace):
        fitted = pipe.fit(
            train[:, None, :], prediction_length=HORIZON, context_length=LENGTHS[-1],
            min_past=1, finetune_mode="lora", learning_rate=1e-5, batch_size=BATCH,
            num_steps=steps, seed=seed, output_dir=temp, disable_tqdm=True,
            callbacks=[CheckFit(trace, expected)], logging_nan_inf_filter=False,
        )
    assert len(trace) == steps * BATCH and isinstance(fitted.model, peft.PeftModel)
    assert all(torch.isfinite(v).all() for v in fitted.model.parameters() if v.requires_grad)
    assert any(v.detach().abs().max() > 0 for k, v in fitted.model.named_parameters()
               if "lora_B" in k)
    return fitted, np.asarray(trace, dtype=int)


def complete(x, j, o):
    """Same complete seven-day history, bridge and target requirement as forward.later."""
    return np.isfinite(x[j[:, None], o[:, None] + np.arange(-336, HORIZON)]).all(1)


def cases(d, trace):
    x = d["x"]
    cut, begin, end = period(d)
    s, k = trace.T
    t = begin + k
    assert k.min() > 0 and t.max() + HORIZON <= end
    nlabel = np.isfinite(x[s[:, None], t[:, None] + np.arange(HORIZON)]).sum(1)
    pairs, count = np.unique(np.column_stack((s, t)), axis=0, return_counts=True)
    stats = dict(draws=len(s), unique_origins=len(pairs), repeated_origins=int((count > 1).sum()),
                 full_context=int((k >= LENGTHS[-1]).sum()), min_context=int(min(k.min(), LENGTHS[-1])),
                 short_context=int((k < 336).sum()), missing_any=int((nlabel < HORIZON).sum()),
                 missing_all=int((nlabel == 0).sum()), observed_labels=int(nlabel.sum()))
    # Count coverage of each scored half hour as a training target, even under
    # another origin. All 48 outcomes on eligible days have finite labels.
    diff = np.zeros((len(x), end - begin + 1), dtype=np.int32)
    np.add.at(diff, (s, k), 1)
    np.add.at(diff, (s, k + HORIZON), -1)
    used = diff.cumsum(1) > 0
    j, day = np.indices((len(x), 365 - 8)).reshape(2, -1)
    o = (day + cut - 365) * 48 - GAP
    good = complete(x, j, o)
    j, o = j[good], o[good]
    covered = used[j[:, None], o[:, None] - begin + np.arange(GAP, HORIZON)].sum(1)
    exact = np.isin(j * x.shape[1] + o, s * x.shape[1] + t)
    full = o - begin >= LENGTHS[-1]
    assert np.all(covered[exact] == 48)

    # Count each distinct sampled origin once. Pair only complete cases with
    # a full training context and a later target in the evaluation period.
    js, os = pairs.T
    select = ((os >= begin + LENGTHS[-1]) & (os + YEAR + GAP >= cut * 48)
              & (os + YEAR + HORIZON <= x.shape[1]))
    js, os = js[select], os[select]
    ok = complete(x, js, os) & complete(x, js, os + YEAR)
    js, os = js[ok], os[ok]
    jl, ol = d["j"], d["origin"]
    ok = complete(x, jl, ol)
    assert np.all(ol[ok] + GAP >= cut * 48)
    blocks = [
        pd.DataFrame(dict(period="training", site=j, origin=o, exact=exact, full=full, covered=covered)),
        pd.DataFrame(dict(period="later", site=jl[ok], origin=ol[ok])),
        pd.DataFrame(dict(period="sampled", site=js, origin=os)),
        pd.DataFrame(dict(period="matched", site=js, origin=os + YEAR)),
    ]
    rows = pd.concat(blocks, ignore_index=True)
    rows["group"] = d["g"][rows.site]
    rows["day"] = (rows.origin + GAP) // 48
    return rows, stats


def crps(pred, y, scale):
    # Discrete CRPS with trapezoidal masses on sorted deciles, as in allocation.metrics.
    q = np.sort(pred.astype(float), -1)
    w = np.array([0.15] + [0.1] * 7 + [0.15])
    delta = np.abs(y.astype(float)[:, :, None] - q) - q * (2 * w.cumsum() - 1 - w)
    return (delta * w).sum(-1).mean(-1) * (100 / scale)


@torch.inference_mode()
def score(pipe, d, rows, batch):
    model = pipe.model.eval()
    device = next(model.parameters()).device
    np.testing.assert_allclose(np.asarray(pipe.quantiles)[2:20:2], np.arange(1, 10) / 10)
    points, back = np.unique(rows[["site", "origin"]].to_numpy(), axis=0, return_inverse=True)
    assert points[:, 1].min() >= max(LENGTHS)
    values = np.empty((len(points), len(LENGTHS)))
    for i, size in enumerate(LENGTHS):
        for start in range(0, len(points), batch):
            j, o = points[start:start + batch].T
            x = d["x"][j[:, None], o[:, None] + np.arange(-size, 0)]
            y = d["x"][j[:, None], o[:, None] + np.arange(GAP, HORIZON)]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(context=torch.as_tensor(x, device=device), num_output_patches=4,
                            group_ids=torch.arange(len(j), device=device))
            q = out.quantile_preds[:, 2:20:2, GAP:HORIZON].transpose(1, 2).float().cpu().numpy()
            values[start:start + batch, i] = crps(q, y, d["scale"][j])
        assert np.isfinite(values[:, i]).all()
        print("Scored", len(points), "origins at", size, flush=True)
    return values[back]


def bounded_score(pipe, d, rows, batch):
    """Reduce only the inference batch size. Leave the training recipe unchanged."""
    while True:
        try:
            return score(pipe, d, rows, batch)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
        torch.cuda.empty_cache()
        batch //= 2
        print("Retrying inference at batch size", batch, flush=True)


def summary(rows, scores, reps=3999):
    """Paired group and fortnight weights. Use identical dates within each comparison."""
    rng = np.random.default_rng(744103)
    _, g = np.unique(rows.group, return_inverse=True)
    u = rng.exponential(size=(reps, g.max() + 1))
    # Align sampled and matched fortnights. Calendar days retain distinct period weights.
    day = rows.day.to_numpy() - 364 * rows.period.eq("matched").to_numpy()
    b = (day - day.min()) // 14
    w = rng.exponential(size=(reps, b.max() + 1))
    train = rows.period.eq("training")
    masks = {k: rows.period.eq(k) for k in ("training", "later", "sampled", "matched")}
    full = train & rows.full.eq(True)
    masks.update(exact=full & rows.exact.eq(True),
                 overlap=full & rows.exact.eq(False) & rows.covered.gt(0),
                 untargeted=full & rows.covered.eq(0))
    out = []
    for k, keep in masks.items():
        if not keep.any():
            continue
        x = np.zeros((u.shape[1], w.shape[1], 6))
        np.add.at(x, (g[keep], b[keep]), scores[keep].reshape(-1, 6))
        z = np.einsum("ij,ik,jkl->il", u, w, x, optimize=True)
        total = np.vstack([scores[keep].reshape(-1, 6).sum(0), z]).reshape(-1, 2, 3)
        assert np.isfinite(total).all() and (total > 0).all()
        for i in [1, 0]:
            gain = 100 * (1 - total[:, :, i + 1] / total[:, :, i])
            record = dict(period=k, n=int(keep.sum()), series=rows.site[keep].nunique(),
                          short=LENGTHS[i], long=LENGTHS[i + 1])
            for h, stage in enumerate(("before", "after")):
                for j, name in enumerate(("short", "long")):
                    record[f"{stage}_{name}"] = total[0, h, i + j] / keep.sum()
            for name, result in (("before_gain", gain[:, 0]), ("after_gain", gain[:, 1]),
                                 ("change", gain[:, 1] - gain[:, 0])):
                record[name] = result[0]
                record[name + "_lo"], record[name + "_hi"] = np.percentile(result[1:], [2.5, 97.5])
            out.append((record, gain))
    gaps = []
    for a, b in [("training", "later"), ("sampled", "matched"), ("exact", "untargeted")]:
        for i in [1, 0]:
            draws = {r["period"]: gain for r, gain in out if r["short"] == LENGTHS[i]}
            if a not in draws or b not in draws:
                continue
            gap = draws[b] - draws[a]
            row = dict(base=a, comparison=b, short=LENGTHS[i], long=LENGTHS[i + 1])
            for key, v in (("before_gap", gap[:, 0]), ("after_gap", gap[:, 1]),
                           ("change", gap[:, 1] - gap[:, 0])):
                row[key] = v[0]
                row[key + "_lo"], row[key + "_hi"] = np.percentile(v[1:], [2.5, 97.5])
            gaps.append(row)
    return pd.DataFrame([r for r, _ in out]), pd.DataFrame(gaps)


def run(src, args):
    d = panel(src)
    _, begin, end = period(d)
    train = d["x"][:, begin:end]
    assert train.dtype == np.float32 and len(train) == {"sense": 77, "uci": 80}[src]
    dest = args.output / f"{src}_{args.seed}_{args.steps}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "scores.npz").exists():
        raise FileExistsError(f"Existing scores in {dest}. Use a separate --output.")
    start = time.monotonic()
    model = Chronos2Model.from_pretrained(str(args.model), local_files_only=True).cuda()
    base = Chronos2Pipeline(model=model)
    print(src, "Training", train.shape, flush=True)
    tuned, trace = fit(base, train, args.steps, args.seed, dest)
    rows, stats = cases(d, trace)
    assert (rows.period == "later").sum() == {"sense": 19950, "uci": 27760}[src]
    stats.update(source=src, seed=args.seed, steps=args.steps,
                 trainable=tuned.model.get_nb_trainable_parameters()[0],
                 full_fraction=stats["full_context"] / stats["draws"],
                 exact_1630=int(rows.exact.eq(True).sum()),
                 covered_all=int(rows.covered.eq(48).sum()), covered_none=int(rows.covered.eq(0).sum()))
    print(stats, round(time.monotonic() - start, 1), flush=True)
    pd.DataFrame([stats]).to_csv(dest / "sampling.csv", index=False)
    values = np.stack([bounded_score(m, d, rows, args.batch) for m in (base, tuned)], axis=1)
    assert not np.array_equal(values[:, 0], values[:, 1])
    np.savez_compressed(dest / "scores.npz", scores=values, trace=trace, begin=begin,
                        **{k: rows[k].to_numpy() for k in ("site", "origin", "day", "group")},
                        period=rows.period.to_numpy(dtype="U8"), covered=rows.covered.fillna(-1),
                        exact=rows.exact.eq(True), full=rows.full.eq(True))
    estimates, gaps = summary(rows, values)
    estimates.to_csv(dest / "estimates.csv", index=False)
    gaps.to_csv(dest / "gaps.csv", index=False)
    print(estimates[["period", "n", "short", "long", "before_gain", "after_gain", "change"]]
          .round(3).to_string(index=False), flush=True)
    print(gaps.round(3).to_string(index=False), flush=True)
    print(src, "Seconds", round(time.monotonic() - start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=["sense", "uci"], default=["uci"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=256, help="Inference batch only")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=Path, default=os.getenv("CHRONOS2_ROOT",
                        CACHE if LOCAL else Path(os.getenv("AUDIT_INPUTS", REPL / "inputs")) / "chronos2"))
    args = parser.parse_args()
    os.umask(0o077)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise RuntimeError("Run on physical GPU 0 only.")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 20 * 1024**3 / torch.cuda.get_device_properties(0).total_memory), 0
    )
    torch.set_num_threads(1)
    for src in args.sources:
        run(src, args)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
