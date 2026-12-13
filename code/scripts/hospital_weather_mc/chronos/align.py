"""Reproduce the original V2 minibatch boundaries for the 20 replay cases."""

import numpy as np
import pandas as pd
from forecast import DEST, SRC, fm


def main():
    import torch

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    with np.load(DEST / "paths.npz") as z:
        ix = z["ix"][:20]
    cases = fm.case_frame("test", 1)
    with np.load(SRC / "panel.npz") as z:
        a = {key: z[key] for key in ("hist", "y", "holiday")}
    start = np.argmax(np.isfinite(a["y"]), axis=0)
    # V2 fed blocks of 256 cases to predict_quantiles. Stable context sorting
    # retains their order since every case in this block uses 32,768 slots.
    block = (ix.min() // 256) * 256
    assert ix.max() < block + 256
    all_cases = cases.iloc[block : block + 256]
    assert np.all(all_cases["last"].to_numpy() - start[all_cases.j] + 1 >= 32768)
    # Chronos2Dataset._generate_sequential_batches takes complete groups until
    # it has >=32 rows. Each task contains the target and two covariate rows.
    size = int(np.ceil(32 / 3))
    lo = block + ((ix.min() - block) // size) * size
    hi = block + ((ix.max() - block) // size + 1) * size
    assert hi <= block + 256
    with np.load(SRC / "inputs/temperature_test_d01.npz") as z:
        temp = {key: z[key] for key in ("past", "future")}
    arm = ("large", 32768, "temp")
    items = fm.inputs_for(arm, cases, a, start, temp, lo, hi)
    model = fm.load("large")
    with torch.inference_mode():
        q, _ = model.predict_quantiles(
            items,
            prediction_length=63,
            quantile_levels=fm.LEVELS,
            batch_size=32,
            cross_learning=False,
            context_length=32768,
            symmetric_averaging=False,
            trend_differencing=False,
            context_upsampling=False,
        )
    m = np.stack([x[0].float().cpu().numpy() for x in q])[:, -48:]
    out = np.maximum(0, np.sort(m, axis=-1))
    archive = np.load(SRC / "forecasts/d01/large_c32768_temp.npy", mmap_mode="r")
    records = []
    for group, rows in [("aligned group", np.arange(lo, hi)), ("replay subset", ix)]:
        v = out[rows - lo]
        diff = np.abs(v - archive[rows])
        records.append(
            dict(
                group=group,
                site_days=len(rows),
                quantiles=diff.size,
                changed_quantiles=np.count_nonzero(diff),
                mae_kwh=diff.mean(),
                max_abs_kwh=diff.max(),
            )
        )
    d = pd.DataFrame(records)
    print(d.to_string(index=False))
    d.to_csv(DEST / "alignment.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
