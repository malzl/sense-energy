"""History restrictions without any imputation from outside the recipient window."""

import multiprocessing as mp
import time
import traceback

import numpy as np
import pandas as pd
from features import design
from grid import DEST, END, SCHEDULE, H, save
from models import TRANSFER, VISITS, Fit, dataset
from run import order
from stream import RAM
from summarise import publish, reduce
from verify import evaluate

ARMS = TRANSFER + ["trust_0_" + v for v in VISITS] + ["all_0_" + v for v in VISITS]


def restrict(a):
    # With missing lag inputs allow the learner's missing branch. No forward-fill at all.
    y = pd.DataFrame(a["y"])
    a["hist"] = a["y"]
    for k, j in [("week", 336), ("lastday", 48), ("mean6", 12)]:
        a[k] = y.rolling(j, min_periods=1).mean().shift(1).to_numpy("f").clip(min=0.01)
    # This lag and the local level use at most 342 readings.
    a["innov"] = (
        (y - y.shift(336)).rolling(6, min_periods=1).mean().shift(1).to_numpy("f") / a["week"]
    ).clip(-3, 3)
    # Unscored future intervals still need a numeric prediction for consistent tensors.
    a["week"] = np.nan_to_num(a["week"], nan=1.0)
    return a


def task(key):
    try:
        visit = key.split("_")[-1] in VISITS
        savekey = "strict_" + key
        folder = RAM / "scores" / savekey
        a = restrict(dataset(visit, True))
        tic = time.time()
        f = Fit(a, key)
        print(savekey, "fit", round(time.time() - tic, 2), flush=True)
        for k, b in enumerate(order(a)):
            if time.time() > END - 180:
                break
            path = folder / f"{b}.npz"
            if path.exists():
                continue
            q = f.forecast(b)
            stats = evaluate(a, b, q)
            del q
            save(path, **stats)
            if k % 36 == 0:
                print(savekey, k + 1, round(time.time() - tic, 2), flush=True)
        if folder.is_dir():
            reduce(savekey)
    except Exception:
        print(key, "FAILED", traceback.format_exc(), flush=True)


def check():
    original = dataset(False, False)
    tr, te = original["split"][:2]
    h = np.arange(H)
    u = np.full(H, tr + H, dtype=int)
    j = h % 77
    before = design(original, u, j, u + h, "calendar")
    assert np.isnan(before["wk52"]).all()
    original["hist"][u[0] :] = -99999.0
    after = design(original, u, j, u + h, "calendar")
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
    print("PASS early training origins invariant to future readings", flush=True)
    a = restrict(dataset(False, False))
    b = a["anchors"][0]
    for weeks in [2, 6, 12]:
        i = np.full(77, b)
        j = np.arange(77)
        t = i + np.arange(77) * 5
        now = design(a, i, j, t, "calendar", weeks)
        before = a["hist"][: b - weeks * 336].copy()
        a["hist"][: b - weeks * 336] = -9999
        later = design(a, i, j, t, "calendar", weeks)
        for key in now:
            np.testing.assert_array_equal(now[key], later[key])
        a["hist"][: b - weeks * 336] = before
    print("PASS restricted lag inputs", flush=True)


def shap():
    """TreeSHAP at a fixed random sample of common held-out decision times and leads."""
    a = dataset(False, True)
    fit = Fit(a, "combined")
    model = fit.fits[0]
    area = pd.qcut(a["area"], 3, labels=False)
    rng = np.random.default_rng(20261222)
    n = len(a["scale"])
    rows = []
    for i, b in enumerate(a["anchors"]):
        if time.time() > END - 300:
            break
        d = (i * 17 + 11) % 48
        h = rng.integers(0, 48, 7) + np.arange(7) * 48
        c, day, j = np.indices((6, 7, n)).reshape(3, -1)
        u = b + d // SCHEDULE[c] * SCHEDULE[c]
        t = b + d + h[day]
        end = a["split"][-1]
        k = t.clip(max=end - 1)
        keep = (t < end) & (t >= a["split"][-2]) & (a["clock"][k] == a["clock"][b - 1])
        keep &= a["ok"][b : b + 48].all(0)[j] & np.isfinite(a["y"][k, j])
        c, day, j, u, t = (x[keep] for x in [c, day, j, u, t])
        if not len(j):
            continue
        f = design(a, u, j, t, "combined")
        x = np.column_stack(list(f.values())).astype("f")
        values = model.predict(x, pred_contrib=True, num_threads=1)
        np.testing.assert_allclose(
            values.sum(1), model.predict(x, num_threads=1), rtol=1e-5, atol=1e-5
        )
        part = pd.DataFrame(np.abs(values[:, :-1]), columns=list(f))
        part["area"] = np.nan_to_num(area[j], nan=3).astype(int)
        part["refresh_minutes"] = 30 * SCHEDULE[c]
        part["elapsed_day"] = day + 1
        part["n"] = 1
        keys = ["area", "refresh_minutes", "elapsed_day"]
        rows.append(part.groupby(keys).sum())
        if i % 20 == 0 or i == len(a["anchors"]) - 1:
            tab = pd.concat(rows).groupby(level=[0, 1, 2]).sum()
            tab[list(f)] = tab[list(f)].div(tab.n, axis=0)
            tab["processed_baskets"] = i + 1
            publish(tab.reset_index(), DEST / "shap.csv")
            print("SHAP", i + 1, flush=True)


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        check()
    else:
        while not (RAM / "visit_weather.npz").exists() and time.time() < END - 300:
            time.sleep(20)
        if "--shap" in sys.argv:
            shap()
        else:
            with mp.get_context("spawn").Pool(5, maxtasksperchild=1) as pool:
                pool.map(task, ARMS[-6:] + ARMS[:-6], chunksize=1)
            for k in ARMS:
                if (RAM / "scores" / ("strict_" + k)).exists():
                    reduce("strict_" + k)
