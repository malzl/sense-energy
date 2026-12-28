"""Chronos-3 Large, one aggregate mask per future calendar day plus the full slot grid."""

import argparse
import os
import time

import numpy as np
import pandas as pd
from cohort import OUT, PANEL
from common import load_cases

DEST = OUT / "native"
CACHE = DEST / "private"
OFFSET = 15
HORIZON = OFFSET + 7 * 48


def sample(stride):
    cases = load_cases(1)
    ok = cases.split.eq("test") & cases.eligible
    start = cases.day[ok].min()
    # Deterministic rotating weekdays, with room for all 7 target days.
    select = ((cases.day - start).dt.days % stride == 0) & (
        cases.day <= cases.day[ok].max() - pd.Timedelta(days=6)
    )
    c = cases[ok & select].copy().reset_index(drop=True)
    assert (c["first"] - c["last"] == 16).all()
    return c


def run(stride, batch):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from chronos.chronos3.pipeline import AGGREGATIONS
    from foundation import load

    assert list(AGGREGATIONS) == ["sum", "max", "min"]
    torch.set_num_threads(2)
    torch.manual_seed(413)
    out = CACHE / f"step{stride}"
    out.mkdir(exist_ok=True, parents=True)
    c = sample(stride)
    with np.load(PANEL / "panel.npz") as x:
        hist = x["hist"]
        starts = np.isfinite(x["y"]).argmax(axis=0)
    print("cases", len(c), "issues", c.day.nunique(), flush=True)
    m = load("large")
    q = np.asarray(m.quantiles)
    assert len(q) == 103 and q[51] == 0.5
    times = np.arange(HORIZON)
    mask = torch.tensor((times - OFFSET) // 48 == np.arange(7)[:, None], device="cuda")
    assert (mask.sum(-1) == 48).all()
    started = time.monotonic()
    count = 0
    check = False
    for start in range(0, len(c), 64):
        path = out / f"{start:06d}.npz"
        if path.exists():
            continue
        take = c.iloc[start : start + 64]
        outputs = []
        profiles = []
        for i in range(0, len(take), batch):
            b = take.iloc[i : i + batch]
            inputs = np.full((len(b), 32768), np.nan, dtype="float32")
            for row, (last, j) in enumerate(zip(b["last"], b.j, strict=True)):
                x = hist[max(starts[j], last + 1 - 32768) : last + 1, j]
                inputs[row, -len(x) :] = x
            with torch.inference_mode():
                t = torch.from_numpy(inputs).to("cuda")
                cov = torch.full((len(b), 352), torch.nan, device="cuda")
                states, embedding = m.model.encode(
                    context=t,
                    group_ids=None,
                    future_covariates=cov,
                    num_output_patches=22,
                    num_output_positions=22,
                )
                # Decode one day at a time to reproduce the pipeline's single-mask kernel.
                daily = []
                for daymask in mask:
                    output = m.model.decode(states, embedding, daymask.expand(len(b), 1, -1))
                    daily.append(output.aggregate_preds.float())
                agg = torch.cat(daily, dim=1)
                if not check:
                    for k, name in enumerate(AGGREGATIONS):
                        target = m._predict_step(
                            t, None, cov, 22, aggregation=name, aggregation_mask=mask[k]
                        )
                        torch.testing.assert_close(
                            agg[:, k, k], target[:, :, 0].float(), atol=1e-4, rtol=2e-5
                        )
                    check = True
                    print(
                        "Checked all three aggregate types against single-mask inference.",
                        flush=True,
                    )
                outputs.append(agg.cpu().numpy())
                profiles.append(output.quantile_preds[:, :, OFFSET:HORIZON].float().cpu().numpy())
        y = np.maximum(np.concatenate(outputs), 0)
        z = np.maximum(np.concatenate(profiles).transpose(0, 2, 1), 0)
        assert (
            np.isfinite(y).all()
            and np.isfinite(z).all()
            and (np.diff(y, axis=-1) >= 0).all()
            and (np.diff(z, axis=-1) >= 0).all()
        )
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=take[["last", "j"]].to_numpy(), quantiles=q, agg=y, slots=z)
        tmp.replace(path)
        count += len(take)
        print(
            start + len(take),
            len(c),
            round(count / (time.monotonic() - started), 2),
            "cases/s",
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "GiB",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--stride", type=int, default=8)
    cli.add_argument("--batch", type=int, default=8)
    args = cli.parse_args()
    run(args.stride, args.batch)
