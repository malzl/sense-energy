"""Follow-up on the seven additional tasks with explicit minute resolutions."""

import argparse
import os
import time

import numpy as np
import pandas as pd
from panel import EXTRA, RESULT


def wait(file):
    start = time.monotonic()
    while not file.exists():
        if time.monotonic() - start > 1200:
            raise TimeoutError(file)
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["forecast", "controls", "paths", "score"])
    step = parser.parse_args().step
    if step in ("forecast", "paths"):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(729)
    if step == "forecast":
        from forecast import encode, load
        from panel import inputs
        from synthesis import write

        model, lev = load("base")
    elif step == "controls":
        from baselines_extra import pilot
        from baselines_run import compute
    elif step == "paths":
        from synthesis import read_head, run

        model = read_head()
    else:
        from evaluate import paths, score
    rows = []
    for src in EXTRA:
        f = RESULT / "base" / (src + ".npz")
        control = RESULT / "controls/base" / f.name
        init = RESULT / "implied/base" / (src + ".npy")
        output = RESULT / "alternatives/base" / f.name
        if step == "forecast":
            if not f.exists():
                wait(RESULT / "extra" / f.name)
                write(f, encode("base", model, lev, inputs(src), False))
        elif step == "controls":
            wait(f)
            if not control.exists():
                compute("base", src, f, control)
            if not init.exists():
                pilot(src)
        elif step == "paths":
            wait(init)
            run(model, "base", src)
        else:
            wait(output)
            wait(RESULT / "pathfm" / (src + ".npy"))
            with np.load(f) as z:
                y, tau, se, dim, w, ids = [z[k] for k in ("y", "tau", "se", "dim", "window", "ids")]
            with np.load(RESULT / "extra" / f.name) as z:
                np.testing.assert_array_equal(y, z["y"])
                np.testing.assert_array_equal(ids, z["ids"])
            for name, x in paths(src, "base", ["pathfm", "controls", "direct", "alternatives"]):
                df = score(x, y, tau, se, False, name.startswith("direct_"))
                a = df.groupby([w, dim]).mean().groupby(level=0).mean().mean()
                rows.append(dict(source=src, method=name, cases=len(y), **a))
        print(step, src, flush=True)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(RESULT / "summary/cadence.csv", index=False)
        s = df.pivot(index="source", columns="method", values="ramp")
        print((100 * (1 - s.div(s.pathfm, axis=0))).round(1).to_string())


if __name__ == "__main__":
    main()
