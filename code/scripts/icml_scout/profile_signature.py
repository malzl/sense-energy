"""Event Signature Transfer adaptations with four completed examples.

Compare a conditional covariate with source residuals applied to the
quantiles. See https://arxiv.org/abs/2609.23074, equations (1) to (3).
"""

import os

import numpy as np
from event_transfer import BASE, DEST, score
from profile_events import SOURCES, dataset, summary
from profile_layout import pool_score
from profile_support import choose, predict


def background(x, dow):
    """OLS with 48 phases and linear time. x is ordered Monday to Sunday."""
    order = (dow[:, None] + np.arange(7)) % 7
    z = np.take_along_axis(x, order[:, :, None], axis=1)
    # After removing phase means, every phase has slope times (-3,...,3)
    # days. Day 8 is 4 days after the centre of day 4 at each phase.
    days = np.arange(-3, 4)
    slope = (z.mean(2) @ days) / (days @ days)
    return z.mean(1) + 4 * slope[:, None]


def trial(pipe, src):
    d = dataset(src)
    ids = np.flatnonzero(d["test"])
    a, _, _, _ = choose(d, ids, 1401)
    y = d["y"][ids]
    empty = np.empty((len(ids), 0), int)
    raw, wt = predict(pipe, d, ids, empty)
    calendar, _ = predict(pipe, d, ids, empty, flag=True)
    lifted, _ = predict(pipe, d, ids, a)
    levels = np.asarray(pipe.quantiles)
    loss = {}
    cover = {}
    left, right = [np.argmin(abs(levels - z)) for z in [0.1, 0.9]]

    def add(name, z):
        z = z.clip(0)
        loss[name] = score(z, y, wt)
        cover[name] = ((z[:, :, left] <= y) & (y <= z[:, :, right])).mean(1)

    add("unlabelled", raw)
    add("calendar", calendar)
    add("matched", lifted)
    add("calendar_matched", predict(pipe, d, ids, a, flag=True)[0])
    # Regularise zero readings in the proportional versions only.
    for name, q, base in [
        ("trend", raw, background(d["x"], d["dow"])[a]),
        ("weekday", raw, d["work"][a]),
        ("weekend", calendar, d["off"][a]),
    ]:
        diff = d["y"][a] - base
        shift = diff.mean(1)
        add(name + "_additive", q + shift[:, :, None])
        add(name + "_half", q + 0.5 * shift[:, :, None])
        loss[name + "_mix"] = pool_score((q[:, None] + diff[:, :, :, None]).clip(0), y, wt)
        floor = 1e-3
        if name == "trend":
            logbase = background(np.log(np.maximum(d["x"], floor)), d["dow"])[a]
        else:
            logbase = np.log(np.maximum(base, floor))
        logfactor = (np.log(np.maximum(d["y"][a], floor)) - logbase).mean(1)
        add(name + "_proportional", q * np.exp(logfactor[:, :, None]))
        add(name + "_proportional_half", q * np.exp(0.5 * logfactor[:, :, None]))
    result = summary(d, ids, loss)
    j = d["j"][ids]
    result["coverage"] = result.model.map(
        {k: np.average(v, weights=1 / np.bincount(j)[j]) for k, v in cover.items()}
    )
    return result


if __name__ == "__main__":
    import torch
    from chronos import Chronos3Pipeline

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(18031)
    torch.set_num_threads(1)
    pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
    pipe.model.eval()
    with torch.inference_mode():
        for src in SOURCES:
            tab = trial(pipe, src)
            tab.to_csv(DEST / (src + "_signature.csv"), index=False)
            print(
                src, tab[tab.reference.eq("calendar")].round(4).to_string(index=False), flush=True
            )
