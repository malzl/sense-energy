"""Verify native arrays in RAM. Match one pre-assigned decision on sampled days."""

import time
import traceback

import numpy as np
from dispatch import COV, order, phase, refresh
from features import prepare_inputs
from grid import END, SCHEDULE, H, P, load, save
from numba import njit
from stream import RAM
from verify import evaluate, exact


def daily_truth(a):
    y = a["y"].reshape(-1, 48, len(a["scale"])) / a["scale"]
    x = np.stack([y.sum(1), y.max(1), y.min(1)], axis=-1)
    x[a["clock_change"][::48]] = np.nan
    i, j = a["split"][:2] // 48
    cutoff = np.nanquantile(x[i:j], [0.90, 0.95, 0.99], axis=0)
    return x, cutoff


@njit(cache=True)
def score_days(y, threshold, q, p):
    z = np.zeros((len(y), y.shape[1], 3, 16), np.float32)
    for d in range(len(y)):
        for s in range(y.shape[1]):
            for k in range(3):
                obs = y[d, s, k]
                if not np.isfinite(obs) or not np.isfinite(q[d, s, k, 0]):
                    continue
                x = q[d, s, k]
                r = z[d, s, k]
                r[0] = 1.0
                e = x[len(p) // 2] - obs
                r[2] = abs(e)
                r[3] = e
                r[4] = int(x[11] <= obs <= x[-12])
                r[5] = x[-12] - x[11]
                for i in range(3):
                    t = threshold[i, s, k]
                    v, w, prob = exact(x, p, obs, t)
                    r[1] = v
                    r[6 + 3 * i] = w
                    r[7 + 3 * i] = (prob - int(obs > t)) ** 2
                    r[8 + 3 * i] = int(obs > t)
    return z


def read_day(dest, a, b, phase_id, all_origins):
    steps = np.arange(48) if all_origins else refresh(phase_id)
    n = len(a["scale"])
    daily = np.full((48, 7, n, 3, len(P)), np.nan, "f")
    q = None
    for u in steps:
        with np.load(dest / f"{u:02d}.npz") as f:
            assert f["origin"] == b + u
            if q is None:
                p = f["p"]
                q = np.full((48, n, H, len(p)), np.nan, "f")
            assert np.array_equal(f["p"], p)
            q[u] = f["q"] / a["scale"][:, None, None]
            if "daily" in f.files:
                daily[u] = f["daily"].transpose(1, 0, 2, 3) / a["scale"][None, :, None, None]
    result = evaluate(a, b, q, p, -1 if all_origins else phase_id)
    if len(p) == 103:
        assert np.array_equal(p, P) and np.isclose(p[11], 0.1)
        truth, thr = daily_truth(a)
        agg = np.zeros((n, 6, 7, 3, 16), "f")
        ready = a["ok"][b : b + 48].all(0)
        obs = np.full((48, 7, n, 3), np.nan)
        for u in steps:
            day = (b + u + 47) // 48
            end = min(day + 7, a["split"][-1] // 48)
            for k in range(day, end):
                if a["clock"][48 * k + 47] == a["clock"][b - 1] and k >= a["split"][-2] // 48:
                    obs[u, k - day, ready] = truth[k, ready]
        scores = score_days(obs.reshape(-1, n, 3), thr, daily.reshape(-1, n, 3, len(P)), p).reshape(
            48, 7, n, 3, 16
        )
        # Compare the same complete future dates, including decisions either side of midnight.
        # 384 predicted slots allow seven dates, but a stale issue's 7 direct heads may not.
        for d in range(48) if all_origins else [phase_id]:
            first = (b + d + 47) // 48
            length = min(7, 7 - (first - ((b + 47) // 48)))
            for i, c in enumerate(SCHEDULE):
                u = (d // c) * c
                shift = first - ((b + u + 47) // 48)
                agg[:, i, :length] += scores[u, shift : shift + length].transpose(1, 0, 2, 3)
        result["daily"] = agg
    result["p"] = p
    return result


def loop():
    data = {}
    failed = set()
    while True:
        work = 0
        paths = sorted((RAM / "native").glob("*/*"))
        for path in paths:
            key, b = path.parent.name, int(path.name)
            if (key, b) in failed:
                continue
            visit = key in COV
            if visit not in data:
                a = prepare_inputs(load("visit" if visit else "main"), visit)
                data[visit] = a, order(a)
            a, seq = data[visit]
            i = seq.index(b)
            for full in [False, True]:
                out = RAM / "scores" / (("full_" if full else "rotate_") + key) / f"{b}.npz"
                done = (path / "full").exists()
                if out.exists() or not (done or (not full and (path / "sample").exists())):
                    continue
                try:
                    save(out, **read_day(path, a, b, phase(i), full))
                    work += 1
                    print(key, b, "complete" if full else "rotating", flush=True)
                except Exception:
                    print("FAILED", key, b, traceback.format_exc(), flush=True)
                    failed.add((key, b))
        if time.time() > END + 60 and work == 0:
            return
        if not work:
            time.sleep(20)


if __name__ == "__main__":
    loop()
