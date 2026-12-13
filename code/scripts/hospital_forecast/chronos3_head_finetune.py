"""Train the output layer of Chronos-3 Large on the sites' past readings and score it against the
untrained output layer on the same encoder states.

Protocol
- Model: Chronos-3 Large (1,507 million weights), float32 on the CPU. The encoder and the input
  layers stay fixed. Only output_patch_embedding is trained (22.1 million weights: the layer that
  turns each forecast token of the encoder into 103 quantiles for 16 half-hours). A one-step
  check on Chronos-3 Base showed that a step of 1e-6 on the encoder raised the loss, while the
  same step on the output layer lowered it.
- Inputs: as the archived zero-shot Large forecasts (chronos3_forecast.forecast): 32,768
  half-hours of history (NaN before the record), the pipeline's predict_quantiles,
  cross_learning=False, the horizon of each lead. Symmetric averaging (a second pass on the
  negated series) is off in every new run, to halve the CPU time; the archived GPU forecasts
  (bfloat16) used it.
- Windows: issues at 16:00 local time, as in the test schedule. Validation: for each site, the
  four issues whose 689-step targets end last before the earliest test issue (CUT), 7 days apart.
  Training: issues every 12 days back from the last issue whose targets end before the first
  validation target, with at least 16,384 half-hours of record before the issue. Windows with
  less than half of the targets or of the last week of history observed are left out.
- Fit: encoder states of the forecast tokens are cached once. The loss is the model's own
  (quantile loss summed over its 103 levels, in its normalised units). AdamW without weight decay,
  constant rate, batch 32, rates 1e-6 to 1e-4, validation loss at step 0 and every 50 steps, at
  most 3,000 steps; a rate stops after 10 checks without a new low. The rate and step with the
  lowest validation loss are kept. No forecasts are made if no step beats step 0.
- Forecasts: weights fixed for the whole test window. Each scheduled test origin runs through the
  encoder once and through both output layers, so the paired difference isolates the training.
- Scores: site-scaled CRPS of the 13 benchmark quantiles (engineered_scores.SitePanel), paired 95%
  intervals from 14-day date blocks, against the untrained layer on the CPU and against the
  archived GPU forecasts of Chronos-3 Large.

Steps (CPU only; THREADS sets the torch threads, default 8):
    project env:  python chronos3_head_finetune.py prepare
    chronos3 env: python chronos3_head_finetune.py cache
                  python chronos3_head_finetune.py fit
                  python chronos3_head_finetune.py predict --leads 1 14
    project env:  python chronos3_head_finetune.py score
Outputs in results/experiments/hospital_forecast/main/chronos3_head/.
"""

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from types import SimpleNamespace

THREADS = int(os.environ.get("THREADS", "8"))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(THREADS)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parents[2] / "results/experiments/hospital_forecast/main/chronos3_head"

CUT = 42894  # index of 2025-05-18 15:00 UTC in panel.npz, the earliest test issue
H = 689  # longest native horizon of the test schedule (14-day lead), half-hours
CONTEXT = 32768
PATCH = 16
MIN_RECORD = 16384
EVERY = 12  # days between training issues
LEADS = (1, 2, 3, 7, 14)
LEVELS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]
RATES = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)
BATCH = 32
MAX_STEPS = 3000
CHECK = 50
PATIENCE = 10
SEED = 413
LARGE_ID = "amazon/chronos-3-large"
LARGE_REVISION = "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"


def dest():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def save_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".npz") as tmp:
        np.savez(tmp, **arrays)
    Path(tmp.name).replace(path)


# ---------------------------------------------------------------- project environment


def prepare():
    """Windows for training, validation and the test origins, saved for the chronos3 env."""
    from design import load
    from foundation import LEVELS as BENCHMARK
    from horizon_design import LEADS as SCHEDULE
    from horizon_design import at_lead

    assert list(BENCHMARK) == LEVELS and tuple(SCHEDULE) == LEADS
    main, issues, arrays = load("main")
    assert main / "chronos3_head" == OUT
    out = dest()
    hist = arrays["hist"]
    utc = pd.DatetimeIndex(pd.to_datetime(arrays["utc"]))
    utc = utc.tz_localize("UTC") if utc.tz is None else utc
    local = utc.tz_convert("Europe/London")
    issue = np.flatnonzero((local.hour == 16) & (local.minute == 0))
    assert set(np.diff(issue)) <= {46, 48, 50}

    test = issues.query("split == 'test'").reset_index(drop=True)
    mask = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, h).eligible for h in LEADS]
    )
    keys = {lead: at_lead(test, arrays, lead).loc[mask] for lead in LEADS}
    lasts = np.concatenate([k["last"].to_numpy() for k in keys.values()])
    assert np.isin(lasts, issue).all() and lasts.min() == CUT

    def usable(j, last):
        target = hist[last + 1 : last + 1 + H, j]
        week = hist[max(last - 335, 0) : last + 1, j]
        return np.isfinite(target).mean() >= 0.5 and np.isfinite(week).mean() >= 0.5

    def windows(lasts):
        pairs = [(j, last) for last in lasts for j in range(hist.shape[1]) if usable(j, last)]
        return np.array(pairs, dtype=np.int64).reshape(-1, 2)

    top = np.flatnonzero(issue + H <= CUT)[-1]
    valid_last = issue[top - 7 * np.arange(4)]
    first = np.flatnonzero(issue + H <= valid_last.min())[-1]
    train_pos = np.arange(first, -1, -EVERY)
    train_last = issue[train_pos]
    train_last = train_last[train_last + 1 >= MIN_RECORD]
    train, valid = windows(train_last), windows(valid_last)

    tests = {}
    for lead, k in keys.items():
        last = k["last"].to_numpy()
        start = k["first"].to_numpy() - last - 1
        count = k.n.to_numpy()
        tests[f"rows_{lead}"] = k.index.to_numpy()
        tests[f"j_{lead}"] = k.j.to_numpy()
        tests[f"last_{lead}"] = last
        tests[f"steps_{lead}"] = start[:, None] + np.minimum(np.arange(50), count[:, None] - 1)
        tests[f"horizon_{lead}"] = np.array(int((start + count).max()))
    save_npz(
        out / "inputs.npz",
        hist=hist,
        train=train,
        valid=valid,
        utc=np.array([str(t) for t in utc]),
        **tests,
    )
    span = dict(
        train_windows=len(train),
        train_issues=len(train_last),
        train_first_issue_utc=str(utc[train_last.min()]),
        train_last_issue_utc=str(utc[train_last.max()]),
        valid_windows=len(valid),
        valid_issues_utc=[str(utc[i]) for i in sorted(valid_last)],
        cut_utc=str(utc[CUT]),
        test_origins={lead: int(len(k)) for lead, k in keys.items()},
    )
    (out / "windows.json").write_text(json.dumps(span, indent=2))
    print(json.dumps(span, indent=2), flush=True)


# ---------------------------------------------------------------- chronos3 environment


def pipeline():
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(THREADS)
    root = Path.home() / ".cache/huggingface/hub/models--amazon--chronos-3-large/snapshots"
    model = Chronos3Pipeline.from_pretrained(
        str(root / LARGE_REVISION), device_map="cpu", dtype=torch.float32
    )
    model.model.eval()
    return model


def _same(a, b):
    import torch

    return (
        a.shape == b.shape
        and torch.equal(torch.isnan(a), torch.isnan(b))
        and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
    )


class Encoder:
    """Stands in for model.encode: records each call, or replays the recorded calls in order."""

    def __init__(self, model):
        self.inner = model.encode
        self.replay = False
        self.calls = []
        model.encode = self

    def __call__(self, *args, **kwargs):
        context = kwargs["context"] if "context" in kwargs else args[0]
        if self.replay:
            recorded, result = self.calls.pop(0)
            assert _same(recorded, context), "replayed encoder call has other inputs"
            return result
        result = self.inner(*args, **kwargs)
        self.calls.append((context.detach().clone(), result))
        return result


def _history(hist, last, sites):
    steps = last[:, None] + np.arange(1 - CONTEXT, 1)
    history = hist[steps.clip(min=0), sites[:, None]].astype(hist.dtype)
    history[steps < 0] = np.nan
    return history


def _run(model, history, horizon):
    import torch

    with torch.inference_mode():
        q, _ = model.predict_quantiles(
            history[:, None, :],
            prediction_length=horizon,
            quantile_levels=LEVELS,
            context_length=CONTEXT,
            batch_size=1,
            cross_learning=False,
            symmetric_averaging=False,
        )
    return torch.stack([x[0] for x in q]).float().numpy()


def loss_of(model, head, hidden, loc, scale, target):
    """The model's own training loss for cached forecast-token states and a given output layer."""
    import torch
    from chronos.chronos3.layers import LocScale

    kept = model.output_patch_embedding
    model.output_patch_embedding = head
    try:
        q = model._normalized_quantiles(hidden)
    finally:
        model.output_patch_embedding = kept
    embedding = SimpleNamespace(
        future_target=target, future_target_mask=None, loc_scale=LocScale(loc, scale)
    )
    covariates = torch.zeros(hidden.shape[0], hidden.shape[1], PATCH)
    return model._quantile_loss(q, embedding, covariates)


def cache(chunk=16):
    import torch

    out = dest()
    with np.load(out / "inputs.npz") as a:
        hist = a["hist"]
        parts = {"valid": a["valid"], "train": a["train"]}
    model = pipeline()
    encoder = Encoder(model.model)
    patches = -(-H // PATCH)
    folder = out / "cache"
    folder.mkdir(exist_ok=True)
    start = monotonic()
    for part, pairs in parts.items():
        for lo in range(0, len(pairs), chunk):
            path = folder / f"{part}_{lo:05d}.npz"
            if path.exists():
                continue
            j, last = pairs[lo : lo + chunk, 0], pairs[lo : lo + chunk, 1]
            history = _history(hist, last, j)
            encoder.calls.clear()
            _run(model, history, H)
            assert len(encoder.calls) == len(j), "one encoder call for each window expected"
            hidden, loc, scale = [], [], []
            for row, (context, (states, embedding)) in enumerate(encoder.calls):
                tail = torch.from_numpy(history[row, -336:]).float()
                assert _same(context[0, -336:].float(), tail), "window order changed"
                assert embedding.loc_scale.skip is None
                hidden.append(states[:, -patches:].float().numpy())
                loc.append(embedding.loc_scale.loc.float().numpy())
                scale.append(embedding.loc_scale.scale.float().numpy())
            encoder.calls.clear()
            target = hist[last[:, None] + 1 + np.arange(H), j[:, None]].astype("float32")
            hidden, loc, scale = np.concatenate(hidden), np.concatenate(loc), np.concatenate(scale)
            if lo == 0 and part == "valid":
                _check_loss(model, history[:1], target[:1], hidden[:1], loc[:1], scale[:1])
            save_npz(
                path,
                pairs=pairs[lo : lo + chunk],
                hidden=hidden,
                loc=loc,
                scale=scale,
                target=target,
            )
            done = min(lo + chunk, len(pairs))
            print(f"cache {part}: {done}/{len(pairs)} ({monotonic() - start:.0f} s)", flush=True)
    (out / "cache_hours.txt").write_text(f"{(monotonic() - start) / 3600:.2f}\n")


def _check_loss(model, history, target, hidden, loc, scale):
    """The cached path must give the model's own loss for the same window."""
    import torch

    with torch.inference_mode():
        direct = model.model(
            context=torch.from_numpy(history).float(),
            num_output_patches=-(-H // PATCH),
            future_target=torch.from_numpy(target),
        ).loss.item()
        cached = loss_of(
            model.model,
            model.model.output_patch_embedding,
            torch.from_numpy(hidden),
            torch.from_numpy(loc),
            torch.from_numpy(scale),
            torch.from_numpy(target),
        ).item()
    print(f"loss check: direct {direct:.5f}, cached {cached:.5f}", flush=True)
    assert abs(direct - cached) <= 1e-3 * abs(direct), "cached states do not reproduce the loss"


def _load_cache(part):
    import torch

    files = sorted((dest() / "cache").glob(f"{part}_*.npz"))
    arrays = {k: [] for k in ("pairs", "hidden", "loc", "scale", "target")}
    for path in files:
        with np.load(path) as a:
            for k in arrays:
                arrays[k].append(a[k])
    out = {k: np.concatenate(v) for k, v in arrays.items()}
    with np.load(dest() / "inputs.npz") as a:
        np.testing.assert_array_equal(out["pairs"], a[part])
    return {k: torch.from_numpy(v) for k, v in out.items() if k != "pairs"}


def fit():
    import torch

    out = dest()
    torch.manual_seed(SEED)
    model = pipeline().model
    for p in model.parameters():
        p.requires_grad_(False)
    untrained = model.output_patch_embedding
    train, valid = _load_cache("train"), _load_cache("valid")
    n = len(train["hidden"])

    def evaluate(head):
        total = 0.0
        with torch.no_grad():
            for lo in range(0, len(valid["hidden"]), 64):
                part = {k: v[lo : lo + 64] for k, v in valid.items()}
                b = len(part["hidden"])
                total += b * loss_of(model, head, **part).item()
        return total / len(valid["hidden"])

    zero = evaluate(untrained)
    log, best = [], dict(loss=zero, rate=None, step=0, state=None)
    start = monotonic()
    for rate in RATES:
        rng = np.random.default_rng(SEED)
        head = copy.deepcopy(untrained)
        for p in head.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=0.0)
        low, stale, order = zero, 0, np.array([], dtype=int)
        log.append(dict(rate=rate, step=0, eval_loss=zero))
        for step in range(1, MAX_STEPS + 1):
            if len(order) < BATCH:
                order = np.concatenate([order, rng.permutation(n)])
            idx, order = torch.from_numpy(order[:BATCH]), order[BATCH:]
            loss = loss_of(model, head, **{k: v[idx] for k, v in train.items()})
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % CHECK:
                continue
            value = evaluate(head)
            log.append(dict(rate=rate, step=step, eval_loss=value, train_loss=loss.item()))
            print(
                f"rate {rate:g} step {step}: valid {value:.5f} (untrained {zero:.5f})", flush=True
            )
            if value < best["loss"]:
                best = dict(
                    loss=value, rate=rate, step=step, state=copy.deepcopy(head.state_dict())
                )
            if value < low:
                low, stale = value, 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    if best["state"] is not None:
        torch.save(best["state"], out / "head.pt")
    hours = (
        (out / "cache_hours.txt").read_text().strip()
        if (out / "cache_hours.txt").exists()
        else None
    )
    windows = json.loads((out / "windows.json").read_text())
    protocol = dict(
        model=LARGE_ID,
        revision=LARGE_REVISION,
        trained="output_patch_embedding only",
        trained_weights=int(sum(p.numel() for p in untrained.parameters())),
        precision="float32",
        device="cpu",
        threads=THREADS,
        context=CONTEXT,
        prediction_length=H,
        symmetric_averaging=False,
        optimiser="AdamW, no weight decay, constant rate",
        batch_size=BATCH,
        rates=list(RATES),
        check_every=CHECK,
        patience=PATIENCE,
        max_steps=MAX_STEPS,
        seed=SEED,
        zero_shot_eval_loss=zero,
        best_eval_loss=best["loss"],
        best_rate=best["rate"],
        best_step=best["step"],
        cache_hours=None if hours is None else float(hours),
        fit_hours=round((monotonic() - start) / 3600, 2),
        **windows,
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(
        json.dumps({k: v for k, v in protocol.items() if "windows" not in k}, indent=2), flush=True
    )


def predict(leads, chunk=8):
    import torch

    out = dest()
    protocol = json.loads((out / "protocol.json").read_text())
    if not protocol["best_step"]:
        print("No step beat the untrained output layer; no forecasts made.", flush=True)
        return
    model = pipeline()
    untrained = model.model.output_patch_embedding
    trained = copy.deepcopy(untrained)
    trained.load_state_dict(torch.load(out / "head.pt"))
    encoder = Encoder(model.model)
    with np.load(out / "inputs.npz") as a:
        hist = a["hist"]
        keys = {
            k: a[k] for k in a.files if k.split("_")[0] in ("rows", "j", "last", "steps", "horizon")
        }
    for lead in leads:
        folder = out / f"d{lead:02d}"
        folder.mkdir(exist_ok=True)
        targets = {v: folder / f"large_{v}_c{CONTEXT}.npz" for v in ("cpu", "head")}
        if all(p.exists() for p in targets.values()):
            continue
        rows, sites, last = keys[f"rows_{lead}"], keys[f"j_{lead}"], keys[f"last_{lead}"]
        steps, horizon = keys[f"steps_{lead}"], int(keys[f"horizon_{lead}"])
        chunks = folder / "chunks"
        chunks.mkdir(exist_ok=True)
        parts, start = [], monotonic()
        for lo in range(0, len(rows), chunk):
            hi = min(lo + chunk, len(rows))
            path = chunks / f"{lo:05d}.npz"
            parts.append(path)
            if path.exists():
                continue
            history = _history(hist, last[lo:hi], sites[lo:hi])
            raw = {}
            for variant, head in (("cpu", untrained), ("head", trained)):
                model.model.output_patch_embedding = head
                encoder.replay = variant == "head"
                values = _run(model, history, horizon)
                raw[variant] = np.take_along_axis(values, steps[lo:hi, :, None], axis=1)
            assert not encoder.calls, "every encoder call must be replayed once"
            model.model.output_patch_embedding = untrained
            encoder.replay = False
            save_npz(path, row=rows[lo:hi], **raw)
            print(f"lead {lead}: {hi}/{len(rows)} ({monotonic() - start:.0f} s)", flush=True)
        merged = {v: [] for v in targets}
        ids = []
        for path in parts:
            with np.load(path) as a:
                ids.append(a["row"])
                for v in merged:
                    merged[v].append(a[v])
        np.testing.assert_array_equal(np.concatenate(ids), rows)
        for v, path in targets.items():
            forecast = np.sort(np.concatenate(merged[v]), axis=-1)
            assert np.isfinite(forecast).all()
            save_npz(path, row=rows, levels=np.array(LEVELS), forecast=forecast)
        shutil.rmtree(chunks)


# ---------------------------------------------------------------- project environment


def _grid(path, rid, slots):
    with np.load(path) as a:
        levels = np.round(a["levels"], 6)
        ids = [list(levels).index(round(v, 6)) for v in LEVELS]
        pos = pd.Index(a["row"]).get_indexer(rid)
        assert (pos >= 0).all(), path
        q = a["forecast"][pos, slots][:, ids].astype("float64")
    return np.maximum.accumulate(q, axis=1)


def score():
    from design import load
    from engineered_scores import SitePanel

    out = dest()
    main, issues, arrays = load("main")
    test = issues.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    rid, slots = np.where(panel.mask)
    assert (len(rid), panel.ns, panel.dates) == (239703, 77, 69)
    native = main / "chronos3/native"
    models = {
        "large_head_c32768": lambda d: out / d / f"large_head_c{CONTEXT}.npz",
        "large_cpu_c32768": lambda d: out / d / f"large_cpu_c{CONTEXT}.npz",
        "large_c32768": lambda d: native / d / "large_c32768.npz",
    }
    references = ("large_cpu_c32768", "large_c32768")
    full = np.full((*panel.mask.shape, len(LEVELS)), np.nan)
    scores, paired = [], []
    for lead in LEADS:
        folder = f"d{lead:02d}"
        if not models["large_head_c32768"](folder).exists():
            continue
        blocks = {}
        for name, path in models.items():
            full[panel.mask] = _grid(path(folder), rid, slots)
            result, blocks[name] = panel.evaluate(full)
            scores.append(dict(lead=lead, model=name, **result))
        for name in blocks:
            for ref in references:
                if ref == name:
                    continue
                pick = ("site_ncrps", "site_nmae", "coverage80")
                for r in panel.compare({m: blocks[name][m] for m in pick}, blocks[ref]):
                    paired.append(dict(lead=lead, model=name, reference=ref, **r))
    pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    view = pd.DataFrame(scores).pivot(index="model", columns="lead", values="site_ncrps")
    print(view.round(3).to_string())
    p = pd.DataFrame(paired)
    print(
        p.query("metric == 'site_ncrps'")
        .assign(ci=lambda d: d.lo.round(3).astype(str) + " to " + d.hi.round(3).astype(str))[
            ["lead", "model", "reference", "change", "ci"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=("prepare", "cache", "fit", "predict", "score"))
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=(1, 14))
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "cache":
        cache()
    elif args.step == "fit":
        fit()
    elif args.step == "predict":
        predict(args.leads)
    else:
        score()
