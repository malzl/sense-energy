"""Median forecasts of TimeXer from readings alone and with the calendar, needed for its bias on extreme days.
python timexer_median.py INPUTS PART PARTS      INPUTS is history or calendar
"""

import sys
from pathlib import Path

import numpy as np
from scenario_base import RAM, panel


def main():
    inputs, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    a = panel()
    sys.path.insert(0, str(Path(__file__).parents[1] / "hospital_transformer"))
    import evaluate
    import torch
    from data import Panel

    torch.set_num_threads(1)
    p = Panel("cpu")
    nets, lookback = evaluate.networks(inputs, p)
    folder = RAM / f"runs/timexer_{inputs}/issued"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    from grid import P

    mid = int(np.abs(np.asarray(P) - 0.5).argmin())
    for b in a["anchors"][part::parts]:
        f = folder / f"{b}.npz"
        if not f.exists():
            q = np.asarray(evaluate.forecast(nets, b, panel=p, inputs=inputs, lookback=lookback))
            np.savez(f, q=q[:, :, [mid, mid]].astype("f4"))
    print(inputs, part, "done", flush=True)


if __name__ == "__main__":
    main()
