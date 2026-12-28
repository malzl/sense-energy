"""Test whether a preferred factor requires access to the forecast series.

A common 11 means follow the gap. A fourth repetition of the 16th desired
step ends exactly at the last output position of the 64-step model.
"""

import os
import time

import numpy as np
import pandas as pd
from scale_training import DEST, matched, network, read, tensors, torch, SEEDS, SOURCES


@torch.inference_mode()
def measure(model, test):
    x, y, scale = test
    x = x.reshape(-1, 112, 3).mean(-1)
    y = y.reshape(-1, 16, 3).mean(-1)[:, :11].double()
    model.eval()
    weights = torch.tensor([0.15] + [0.1] * 7 + [0.15], device=x.device, dtype=torch.float64)
    coeff = 2 * weights.cumsum(0) - 1 - weights
    allscores = []
    for f in (1, 2, 3, 4):
        a = x.repeat_interleave(f, dim=1)
        vals = []
        for start in range(0, len(a), 512):
            sel = slice(start, start + 512)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = model(context=a[sel]).quantile_preds[:, :, 5 * f : 16 * f]
            q = q.double().sort(1).values.transpose(1, 2).reshape(-1, 11, f, 9).mean(2)
            v = (weights * ((q - y[sel, :, None]).abs() - q * coeff)).sum(-1)
            vals.append(100 * v.mean(-1) / scale[sel])
        allscores.append(torch.cat(vals))
    s = torch.stack(allscores, dim=1).cpu().numpy()
    assert np.isfinite(s).all()
    return s


def evaluate():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        min(0.115, 4.5e9 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    net = network("tiny")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    results = []
    with torch.cuda.stream(stream):
        for source in SOURCES:
            d = read(source)
            data = tensors(d)
            selected = torch.isfinite(data[1]).all(1)
            ids = selected.cpu().numpy().nonzero()[0]
            tests = tuple(a[selected] for a in data[1:])
            series = d["j"][ids]
            for scheme in ("frozen", "fine", "coarse"):
                scores = []
                for seed in SEEDS[:1] if scheme == "frozen" else SEEDS:
                    if scheme == "frozen":
                        s = measure(net, tests)
                    else:
                        s = np.full((len(ids), 4), np.nan)
                        for fold in (0, 1):
                            idx = d["fold"][series] != fold
                            model = matched(
                                net, d, data[0], fold, seed, 3 if scheme == "coarse" else 1
                            )
                            s[idx] = measure(model, tests)[idx]
                            del model
                    assert np.isfinite(s).all()
                    scores.append(np.stack([s[series == j].mean(0) for j in np.unique(series)]))
                    print(source, scheme, seed, round(time.monotonic() - t, 1), scores[-1].mean(0))
                site = np.mean(scores, axis=0)
                v = site.mean(0)
                expected = 2 if scheme == "fine" else 0
                wins = int((site.argmin(1) == expected).sum())
                results.append(
                    dict(
                        source=source,
                        scheme=scheme,
                        **{f"factor_{i + 1}": v[i] for i in range(4)},
                        gain=100 * (1 - v[2] / np.sqrt(v[1] * v[3])),
                        winner_count=wins,
                        best_three=int((site.argmin(1) == 2).sum()),
                    )
                )
                print(results[-1])
                pd.DataFrame(results).to_csv(DEST / "matched_factors.csv", index=False)


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
