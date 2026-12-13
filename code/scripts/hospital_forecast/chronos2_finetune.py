"""Fine-tune Chronos-2 once before the test window and score it against the zero-shot model.

Protocol
- Data: the half-hourly meter history of the 77 sites (panel.npz "hist"), univariate, as in the
  zero-shot runs. The fit uses readings up to index CUT (18 May 2025 15:00), the issue time of the
  first test date at the 14-day lead and so the earliest issue of the test schedule. No later
  reading enters the fit.
- Validation: for each site, four series that end 0, 7, 14 and 21 days before CUT. The last
  H = 689 half-hours of each (the longest native horizon of the test schedule) are the validation
  targets. The training series end H + 21 days before CUT, so no validation target is trained on.
- Fit: Chronos2Pipeline.fit, full fine-tuning (peft, which LoRA needs, is not installed), float32
  on the CPU, 2,048 half-hours of context, prediction length H, batch of 32 series, learning rate
  1e-6 (the library default for full fine-tuning) with linear decay, 1,000 steps, validation loss
  from step 0 and every 100 steps. The checkpoint with the lowest validation loss among the saved
  steps is kept (library behaviour). A first run at 1e-5 was stopped after 300 steps: validation
  loss 4.64 (step 0), 4.73, 4.64, 5.01 (training_log_rate1e-05_aborted.csv).
- Forecasts: weights fixed for the whole test window. Every scheduled test origin at the 1-, 2-,
  3-, 7- and 14-day leads (the rows of chronos3/native), 2,048 half-hours of context, the 21
  native quantiles. The zero-shot control runs the pretrained weights through the same code on
  the same CPU in float32, so the paired difference isolates the fine-tuning.
- Scores: site-scaled CRPS of the 13 benchmark quantiles on the 239,703 readings
  (engineered_scores.SitePanel), paired 95% intervals from 14-day date blocks against the
  zero-shot control, the zero-shot GPU runs with 672 and 8,192 readings and Chronos-3 Large.

Steps (project environment, CPU only; THREADS sets the torch threads, default 6):
    python chronos2_finetune.py fit
    python chronos2_finetune.py predict --variant zeroshot finetuned
    python chronos2_finetune.py score
Outputs in results/experiments/hospital_forecast/main/chronos2_finetune/.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

THREADS = int(os.environ.get("THREADS", "6"))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(THREADS)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import load  # noqa: E402
from horizon_design import LEADS, at_lead  # noqa: E402
from spatial import LEVELS  # noqa: E402

CUT = 42894  # index of 2025-05-18 15:00 in panel.npz, the earliest test issue
H = 689  # longest native horizon of the test schedule (14-day lead), half-hours
WEEK = 336
CONTEXT = 2048
STEPS = 1000
BATCH = 32
RATE = 1e-6
SEED = 413
MODEL_ID = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


def dest():
    out, _, _ = load("main")
    path = out / "chronos2_finetune"
    path.mkdir(exist_ok=True)
    return path


def pipeline(path=None):
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(THREADS)
    if path is None:
        return BaseChronosPipeline.from_pretrained(
            MODEL_ID, revision=REVISION, device_map="cpu", torch_dtype=torch.float32
        )
    return BaseChronosPipeline.from_pretrained(
        str(path), device_map="cpu", torch_dtype=torch.float32
    )


def fit(rate=RATE):
    import torch

    out = dest()
    _, _, arrays = load("main")
    hist = arrays["hist"].astype("float32")
    end = CUT + 1
    train = [np.ascontiguousarray(hist[: end - H - 3 * WEEK, j]) for j in range(hist.shape[1])]
    valid = [
        np.ascontiguousarray(hist[: end - k * WEEK, j])
        for k in range(4)
        for j in range(hist.shape[1])
    ]
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = pipeline()
    work = out / "trainer"
    start = monotonic()
    tuned = model.fit(
        train,
        prediction_length=H,
        validation_inputs=valid,
        finetune_mode="full",
        context_length=CONTEXT,
        learning_rate=rate,
        num_steps=STEPS,
        batch_size=BATCH,
        output_dir=work,
        finetuned_ckpt_name="best",
        eval_on_start=True,
        seed=SEED,
        logging_steps=25,
        disable_tqdm=True,
    )
    hours = (monotonic() - start) / 3600
    finalize(rate, hours, best=work / "best")
    return tuned


def finalize(rate=RATE, hours=None, best=None, stopped_at=None):
    """Keep the checkpoint with the lowest validation loss and write the log and protocol.

    After a stopped fit (stopped_at), the kept checkpoint is the trainer's best saved one.
    """
    out = dest()
    work = out / "trainer"
    _, _, arrays = load("main")
    utc = pd.to_datetime(arrays["utc"])
    end = CUT + 1
    states = sorted(
        work.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    state = json.loads(states[-1].read_text()) if states else {}
    history = state.get("log_history", [])
    pd.DataFrame(history).to_csv(out / "training_log.csv", index=False)
    target = out / "checkpoint"
    if target.exists():
        shutil.rmtree(target)
    source = best if best is not None else Path(state["best_model_checkpoint"])
    shutil.move(str(source), target)
    for leftover in work.glob("checkpoint-*"):
        shutil.rmtree(leftover)
    protocol = dict(
        model=MODEL_ID,
        revision=REVISION,
        mode="full",
        precision="float32",
        device="cpu",
        threads=THREADS,
        context=CONTEXT,
        prediction_length=H,
        batch_size=BATCH,
        learning_rate=rate,
        schedule="linear decay, no warm-up",
        steps=STEPS,
        steps_run=stopped_at or STEPS,
        stopped_early=(
            None
            if stopped_at is None
            else "validation loss stayed above its lowest value (step 100) at all five later checks"
        ),
        seed=SEED,
        cut_index=CUT,
        cut_utc=str(utc[CUT]),
        training_end_utc=str(utc[end - H - 3 * WEEK - 1]),
        validation="4 series per site ending 0, 7, 14, 21 days before the cut; last H targets",
        selection="lowest validation loss of the checkpoints every 100 steps",
        sites=int(arrays["hist"].shape[1]),
        fit_hours=None if hours is None else round(hours, 2),
        **_selected(history, state),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(json.dumps(protocol, indent=2), flush=True)


def _selected(history, state):
    """The kept checkpoint (lowest validation loss among the saved steps) and step 0."""
    evals = {int(h["step"]): h["eval_loss"] for h in history if "eval_loss" in h}
    kept = state.get("best_model_checkpoint")
    step = int(Path(kept).name.split("-")[1]) if kept else None
    return dict(
        best_step=step,
        best_eval_loss=state.get("best_metric"),
        zero_shot_eval_loss=evals.get(0),
        eval_loss_by_step=evals,
    )


def predict(variant, leads, batch_size=64):
    import torch

    out = dest()
    _, issues, arrays = load("main")
    test = issues.query("split == 'test'").reset_index(drop=True)
    model = pipeline(None if variant == "zeroshot" else out / "checkpoint")
    levels = list(model.quantiles)
    assert 0.5 in levels and np.all(np.diff(levels) > 0)
    mask = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, h).eligible for h in LEADS]
    )
    hist = arrays["hist"].astype("float32")
    for lead in leads:
        folder = out / f"d{lead:02d}"
        folder.mkdir(exist_ok=True)
        target = folder / f"{variant}_c{CONTEXT}.npz"
        if target.exists():
            continue
        keys = at_lead(test, arrays, lead).loc[mask]
        rows = keys.index.to_numpy()
        last = keys["last"].to_numpy()
        sites = keys.j.to_numpy()
        horizon = int((keys["first"] + keys.n - keys["last"] - 1).max())
        steps = (keys["first"].to_numpy() - last - 1)[:, None] + np.minimum(
            np.arange(50), keys.n.to_numpy()[:, None] - 1
        )
        assert last.min() + 1 >= CONTEXT and steps.max() < horizon <= H
        chunks = folder / f"{variant}_chunks"
        chunks.mkdir(exist_ok=True)
        block = batch_size * 16
        parts = []
        start = monotonic()
        for lo in range(0, len(keys), block):
            hi = min(lo + block, len(keys))
            path = chunks / f"{lo:05d}.npz"
            parts.append(path)
            if path.exists():
                continue
            history = hist[last[lo:hi, None] + np.arange(1 - CONTEXT, 1), sites[lo:hi, None]]
            with torch.inference_mode():
                q, _ = model.predict_quantiles(
                    torch.from_numpy(history[:, None, :]),
                    prediction_length=horizon,
                    quantile_levels=levels,
                    batch_size=batch_size,
                    cross_learning=False,
                )
            values = torch.stack([x[0] for x in q]).float().numpy()
            raw = np.take_along_axis(values, steps[lo:hi, :, None], axis=1)
            assert np.isfinite(raw).all()
            with NamedTemporaryFile(dir=chunks, delete=False) as tmp:
                np.savez(tmp, row=rows[lo:hi], raw=raw)
            Path(tmp.name).replace(path)
            print(f"{variant} D{lead}: {hi}/{len(keys)} ({monotonic() - start:.0f} s)", flush=True)
        ids, grids = [], []
        for path in parts:
            with np.load(path) as a:
                ids.append(a["row"])
                grids.append(a["raw"])
        np.testing.assert_array_equal(np.concatenate(ids), rows)
        raw = np.concatenate(grids)
        with NamedTemporaryFile(dir=folder, delete=False, suffix=".npz") as tmp:
            np.savez(tmp, row=rows, levels=levels, forecast=np.maximum(0, np.sort(raw, axis=-1)))
        Path(tmp.name).replace(target)
        shutil.rmtree(chunks)


def _grid(path, rid, slots):
    with np.load(path) as a:
        levels = np.round(a["levels"], 6)
        ids = [list(levels).index(round(v, 6)) for v in LEVELS]
        pos = pd.Index(a["row"]).get_indexer(rid)
        assert (pos >= 0).all(), path
        q = a["forecast"][pos, slots][:, ids].astype("float64")
    return np.maximum.accumulate(q, axis=1)


def score():
    from engineered_scores import SitePanel

    out = dest()
    main, issues, arrays = load("main")
    test = issues.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    rid, slots = np.where(panel.mask)
    assert (len(rid), panel.ns, panel.dates) == (239703, 77, 69)
    native = main / "chronos3/native"
    models = {
        "chronos2_finetuned_c2048": lambda d: out / d / f"finetuned_c{CONTEXT}.npz",
        "chronos2_zeroshot_c2048": lambda d: out / d / f"zeroshot_c{CONTEXT}.npz",
        "chronos2_c672": lambda d: native / d / "chronos2_c672.npz",
        "chronos2_c8192": lambda d: native / d / "chronos2_c8192.npz",
        "large_c32768": lambda d: native / d / "large_c32768.npz",
    }
    references = ("chronos2_zeroshot_c2048", "chronos2_c8192", "large_c32768")
    full = np.full((*panel.mask.shape, len(LEVELS)), np.nan)
    scores, paired = [], []
    for lead in LEADS:
        folder = f"d{lead:02d}"
        blocks = {}
        for name, path in models.items():
            if not path(folder).exists():
                continue
            full[panel.mask] = _grid(path(folder), rid, slots)
            result, blocks[name] = panel.evaluate(full)
            scores.append(dict(lead=lead, model=name, **result))
        for name in blocks:
            for ref in references:
                if ref == name or ref not in blocks:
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
    parser.add_argument("step", choices=("fit", "finalize", "predict", "score"))
    parser.add_argument(
        "--variant", nargs="+", choices=("zeroshot", "finetuned"), default=("zeroshot", "finetuned")
    )
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--rate", type=float, default=RATE, help="learning rate of the fit")
    parser.add_argument("--stopped-at", type=int, help="last step of a stopped fit (finalize)")
    parser.add_argument("--hours", type=float, help="duration of a stopped fit (finalize)")
    args = parser.parse_args()
    if args.step == "fit":
        fit(args.rate)
    elif args.step == "finalize":
        finalize(args.rate, args.hours, stopped_at=args.stopped_at)
    elif args.step == "predict":
        for v in args.variant:
            predict(v, args.leads)
    else:
        score()
