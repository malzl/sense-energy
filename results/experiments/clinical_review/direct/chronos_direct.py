"""Frozen Chronos-3 Large on historical peaks. Issue-day peak is unavailable."""

import argparse
import os
import time

import numpy as np
from common_direct import HERE, LEVELS, history, panel, snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--context", type=int, default=112)
    p = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(p.threads)
    _, test, sub = panel()
    m = Chronos3Pipeline.from_pretrained(
        str(snapshot("large")), device_map=p.device, dtype=torch.float32
    )
    daily, first = history()
    # Draw independently of outcomes. A fixed number of days per site gives equal site weights.
    rng = np.random.default_rng(413)
    draw = []
    for _, g in sub.groupby("j", sort=True):
        ind = rng.permutation(g.index)
        draw.append(ind)
    indices = np.concatenate(
        [np.array([a[t] for a in draw if len(a) > t], int) for t in range(p.start, p.limit)]
    )
    x = test.loc[indices]
    d = x.d.to_numpy()
    j = x.j.to_numpy()
    past = d[:, None] - 2 - np.arange(p.context)[None, ::-1]
    assert np.all((past + 1) * 48 - 1 <= x["last"].to_numpy()[:, None])
    v = np.where(past >= first[j, None], daily[past, j[:, None]], np.nan)
    assert np.isfinite(v).any(1).all()
    dest = HERE / f"chronos_{p.context}_{p.start}_{p.limit}.npz"
    preds = []
    offset = 0
    if dest.exists():
        with np.load(dest) as prior:
            offset = len(prior["case_index"])
            assert np.array_equal(prior["case_index"], indices[:offset])
            assert np.array_equal(prior["levels"], LEVELS)
            assert np.isfinite(prior["quantiles"]).all()
            preds.append(prior["quantiles"])
        print("Previous forecasts", offset, "of", len(indices), flush=True)
    t0 = time.monotonic()
    for b in range(offset, len(indices), p.batch):
        with torch.inference_mode():
            q, _ = m.predict_quantiles(
                v[b : b + p.batch, None, :],
                prediction_length=2,
                quantile_levels=LEVELS,
                batch_size=p.batch,
                cross_learning=False,
                context_length=p.context,
                symmetric_averaging=False,
                trend_differencing=False,
                context_upsampling=False,
            )
            # Horizon 1 is the still-open day at 16:30. Only the day after issue is scored.
            pks = np.stack([a[0, 1, :].float().cpu().numpy() for a in q])
        assert np.isfinite(pks).all()
        preds.append(np.maximum(0, np.sort(pks, axis=1)))
        allpreds = np.concatenate(preds)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, case_index=indices[: len(allpreds)], quantiles=allpreds, levels=LEVELS)
        tmp.replace(dest)
        print(
            len(allpreds),
            len(indices),
            round((len(allpreds) - offset) / (time.monotonic() - t0), 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
