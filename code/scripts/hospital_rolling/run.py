"""Restartable CPU experiment queue. Each model sees the same decision days."""

import argparse
import multiprocessing as mp
import shutil
import time
import traceback

import numpy as np
from grid import END, save
from models import EXTERNAL, PEERS, PLAIN, REFERENCES, TRANSFER, VISITS, Fit, dataset
from stream import RAM
from verify import evaluate

TASKS = (
    REFERENCES
    + PLAIN
    + ["refit"]
    + ["all_0_calendar", "site_0_calendar", "trust_0_calendar"]
    + ["control", "solar", "ifs", "full", "near", "krige", "outside", "placebo", "combined"]
    + VISITS
    + [
        x
        for x in EXTERNAL + PEERS
        if x
        not in {
            "control",
            "solar",
            "ifs",
            "full",
            "near",
            "krige",
            "outside",
            "placebo",
            "combined",
        }
    ]
    + [x for x in TRANSFER if x not in {"all_0_calendar", "site_0_calendar", "trust_0_calendar"}]
)
assert len(TASKS) == len(set(TASKS))


def ready(arm):
    return (
        arm in REFERENCES + PLAIN + ["refit"]
        or arm.endswith("_calendar")
        or (RAM / ("visit_weather.npz" if arm in VISITS else "main_weather.npz")).exists()
    )


def order(a):
    # Fixed pseudorandom order, ensuring month-spanning coverage early.
    anc = a["anchors"]
    rng = np.random.default_rng(20261221)
    group = [rng.permutation(x) for x in np.array_split(anc, 12)]
    return [g[k] for k in range(max(map(len, group))) for g in group if k < len(g)]


def run(key):
    tic = time.monotonic()

    def log(*msg):
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), key, *msg, flush=True)

    try:
        dest = RAM / "scores" / key
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        a = dataset(
            visit=key in VISITS,
            long=key not in REFERENCES + PLAIN + ["refit"] and not key.endswith("_calendar"),
        )
        tasks = a["anchors"] if key == "refit" else order(a)
        if all((dest / f"{b}.npz").exists() for b in tasks):
            return key, "already scored"
        f = Fit(a, key)
        log("fit", round(time.monotonic() - tic, 1))
        for i, b in enumerate(tasks):
            path = dest / f"{b}.npz"
            if path.exists() and key != "refit":
                continue
            if time.time() > END - 180 or shutil.disk_usage(RAM).free < 30 * 2**30:
                return key, "paused"
            q = f.forecast(b)
            stats = evaluate(a, b, q)
            if not np.isfinite(stats["scores"]).all():
                raise ValueError("Nonfinite score")
            if not path.exists():
                save(path, **stats)
            del q
            if i % 12 == 11 or i < 2:
                log(i + 1, len(tasks), round(time.monotonic() - tic, 1), "seconds")
        return key, "complete"
    except Exception:
        log("FAILED", traceback.format_exc())
        return key, "failed"


def queue(n, keys):
    print(len(keys), "models", n, "workers", flush=True)
    todo, active = list(keys), []
    with mp.get_context("spawn").Pool(n, maxtasksperchild=1) as pool:
        while todo or active:
            for job in active[:]:
                if job.ready():
                    print("DONE", job.get(), flush=True)
                    active.remove(job)
            if time.time() >= END - 240:
                print("Remaining at handback", todo, flush=True)
                todo.clear()
            for k in todo[:]:
                if len(active) >= n:
                    break
                if ready(k):
                    todo.remove(k)
                    active.append(pool.apply_async(run, [k]))
            time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=26)
    p.add_argument("--only", nargs="+", default=TASKS)
    args = p.parse_args()
    queue(args.workers, args.only)
