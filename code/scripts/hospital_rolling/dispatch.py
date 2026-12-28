"""Two workers, one nonblocking lock per model/day, one atomic file per origin."""

import fcntl
import os
import shutil
import subprocess
import time
import traceback

import numpy as np
from frozen import SPECS, get_model, infer, setup
from grid import END as RESERVED_UNTIL
from grid import SCHEDULE, load, save
from periods import period_panel
from stream import RAM

# isort: split
from foundation import snapshot

# After the reservation, the shared queue wrapper must acquire a
# physical card's lane and apply the host pre-emption guard before launch.
END = RESERVED_UNTIL
if os.getenv("SENSE_SHARED_LANE") == "1" and time.time() >= RESERVED_UNTIL:
    END = float("inf")


CORE = ["large", "temperature", "flag", "base", "c2", "solar", "trust", "cluster", "all"]
SHORT = ["short", "medium", "sixweeks", "twelveweeks", "delay"]
COV = ["visit", "visits", "stale"]
ALL = CORE + SHORT + [k for k in SPECS if k not in CORE + SHORT]
assert set(ALL) == set(SPECS) and len(ALL) == len(SPECS)


def order(a):
    rng = np.random.default_rng(20261221)
    group = [rng.permutation(x) for x in np.array_split(a["anchors"], 12)]
    return [int(g[k]) for k in range(max(map(len, group))) for g in group if k < len(g)]


def phase(i):
    # Rotate through all ages relative to 16:30 before any phase repeats.
    return (11 + 17 * i) % 48


def refresh(d):
    return np.unique(d // SCHEDULE * SCHEDULE)


# The legacy order/phase helpers above only decode the earlier sampled pilot.
# medium is exclusively the paired history-only comparison to Chronos-2.
DAILY = (
    "large",
    "c2",
    "medium",
    "base",
    "flag",
    "temperature",
    "normal",
    "chronos2flag",
    "chronos2temperature",
    "chronos2solar",
    "solar",
    "baseflag",
    "basetemperature",
    "basesolar",
    "visit",
    "visits",
    "stale",
    "rich",
)
CADENCES = (48, 24, 12)  # 24 h, 12 h, 6 h. No faster issues in this study.
assert all(SPECS[k][3] == "local" for k in DAILY)
assert all(
    SPECS[k][1] == (8192 if k == "medium" or SPECS[k][0] == "chronos2" else 32768) for k in DAILY
)


def plan(full=False):
    if full:
        main, visit = (period_panel(v)["anchors"] for v in (False, True))
    else:
        main, visit = load("main")["anchors"], load("visit")["anchors"]
    for stride in (12,) if full else CADENCES:
        for key in DAILY:
            for b in visit if key in COV else main:
                yield key, int(b), stride


def missing(dest, stride):
    return [
        d
        for d in range(0, 48, stride)
        if not (dest / f"{d:02d}.npz").is_file() and not (dest / f"{d:02d}.verified").is_file()
    ]


def wait_stage(stride, full=False):
    # The other GPU can hold the last lock in the previous stage.
    while time.time() < END - 240:
        for key, b, step in plan(full):
            if step < stride:
                return True
            if step != stride:
                continue
            path = RAM / "native" / key / str(b)
            if missing(path, stride):
                if not path.is_dir():
                    raise RuntimeError(f"Missing directory for {key} {b}")
                with (path / ".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        break
                    if missing(path, stride):
                        raise RuntimeError(f"Unfinished {key} {b} stride {stride}")
        else:
            return True
        time.sleep(2)
    return False


def wait_card(device):
    while time.time() < END - 300:
        used = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                device,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        native = (
            subprocess.run(
                ["tmux", "has-session", "-t", "=sense_overnight_native_" + device],
                capture_output=True,
            ).returncode
            == 0
        )
        if not native and int(used) < 1000:
            return True
        time.sleep(20)
    return False


def compute(model, data, key, b, d, check):
    # A shorter estimation period changed only one hospital input slot.
    # No inter-site attention is allowed in these jobs, so recompute just
    # the affected site in compatible pilot issues.
    old = RAM / "repair" / key / str(b) / f"{d:02d}.npz"
    if not old.exists():
        return infer(model, data, key, b + d, check)
    with np.load(RAM / "repair" / "changes.npz") as change:
        only = change["sites"]
        assert np.all((b + d - SPECS[key][1] <= change["slots"]) & (change["slots"] < b + d))
    update, daily = infer(model, data, key, b + d, check, only=only)
    with np.load(old) as f:
        assert int(f["origin"]) == b + d and f["revision"].item() == snapshot(SPECS[key][0]).name
        np.testing.assert_array_equal(f["p"], model.quantiles)
        q = f["q"]
        q[only] = update[only]
        agg = None
        if daily is not None:
            agg = f["daily"]
            agg[only] = daily[only]
    assert np.isfinite(q).all()
    return q, agg


def run(full=False):
    card = os.environ["CUDA_VISIBLE_DEVICES"]
    assert card in ["0", "1"]
    print("Device", card, "period", "full" if full else "test", flush=True)
    if not full and not wait_card(card):
        return
    import torch

    torch.set_num_threads(1)
    if full:
        torch.cuda.empty_cache()
    assert torch.cuda.device_count() == 1
    cache, failed, flag = {}, set(), set()
    last, model, data = None, None, None
    stride = 12 if full else CADENCES[0]
    for key, b, step in plan(full):
        if step != stride:
            if failed or not wait_stage(stride, full):
                print("Stage stopped", stride, sorted(failed), flush=True)
                return
            print("Finished refresh interval in minutes", stride * 30, flush=True)
            stride = step
        if time.time() > END - 240 or shutil.disk_usage(RAM).free < 36 * 2**30:
            print("Handback or RAM reserve", flush=True)
            return
        if key in failed:
            continue
        dest = RAM / "native" / key / str(b)
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        need = missing(dest, stride)
        if not need:
            continue
        with (dest / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                need = missing(dest, stride)
                if not need:
                    continue
                family = SPECS[key][0]
                if key != last:
                    if SPECS[key][2] not in ["none", "delay", "flag"]:
                        file = RAM / ("visit_weather.npz" if key in COV else "main_weather.npz")
                        while not file.exists() and time.time() < END - 240:
                            time.sleep(20)
                    data = setup(key)
                    if family not in cache:
                        cache[family] = get_model(family)
                    model = cache[family]
                    last = key
                tic = time.time()
                for n, d in enumerate(need):
                    if time.time() > END - 240 or shutil.disk_usage(RAM).free < 36 * 2**30:
                        print("Stopped between origins", flush=True)
                        return
                    q, agg = compute(model, data, key, b, d, key not in flag)
                    flag.add(key)
                    kw = {} if agg is None else dict(daily=agg)
                    save(
                        dest / f"{d:02d}.npz",
                        q=q,
                        p=np.asarray(model.quantiles),
                        origin=b + d,
                        revision=np.array(snapshot(family).name),
                        **kw,
                    )
                    if n == 0 or n + 1 == len(need) or n % 12 == 11:
                        print(
                            time.strftime("%FT%TZ", time.gmtime()),
                            key,
                            b,
                            d,
                            n + 1,
                            len(need),
                            round(time.time() - tic, 2),
                            round(torch.cuda.max_memory_reserved() / 2**30, 1),
                            "GiB",
                            stride * 30,
                            "minutes",
                            flush=True,
                        )
                if stride == 1:
                    (dest / "full").touch()
            except Exception:
                print("FAILED", key, b, traceback.format_exc(), flush=True)
                failed.add(key)
                torch.cuda.empty_cache()
    if failed or not wait_stage(stride, full):
        raise RuntimeError(f"Incomplete stage: {stride} {failed}")
    print("queue complete", "full" if full else "test", flush=True)
    return True


if __name__ == "__main__":
    if run():
        run(full=True)
