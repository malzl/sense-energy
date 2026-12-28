"""Member-preserving inputs for the existing fresh-origin benchmark."""

import numpy as np
from ensemble_source import WX
from functools import lru_cache

KEYS = [
    "temperature",
    "solar",
    "rich",
    "visit",
    "visits",
    "stale",
    "basetemperature",
    "basesolar",
    "chronos2temperature",
    "chronos2solar",
]
VISITS = {"visit", "visits", "stale"}
OFFSET = [0, 24, 12, 36]
VARS = ["temp", "sun_mean", "rain_mean", "humidity_mean", "wind_mean"]


@lru_cache(None)
def meta(name):
    with np.load(WX / name / "info.npz") as v:
        return dict(v)


@lru_cache(None)
def data(name, k, mode):
    if mode == "ecc" and not (WX / name / (k + "_fit.npz")).exists():
        raise FileNotFoundError(k)
    return np.load(WX / name / (k + "_" + mode + ".npy"), mmap_mode="r")


def supported(name, mode, run):
    i = meta(name)
    if run < i["days"][0] or run > i["days"][-1]:
        return False
    if mode == "ecc":
        with np.load(WX / name / "temp_fit.npz") as f:
            if run < i["days"][0] + int(f["warm"]):
                return False
    return True


def paths(name, mode, k, run, age, visit, H=384):
    i = meta(name)
    j = run - i["days"][0]
    assert 0 <= j < len(i["days"]) and i["days"][j] == run
    assert 16 <= age < 64, age
    v = data(name, k, mode)[j]
    target = age + np.arange(H)
    hours = i["hours"] * 2
    # Match the convention in frozen.values for trailing flux intervals.
    last = min(H, int(hours[-1] - age + 1))
    r = np.searchsorted(hours, target[:last])
    if k in ["rain_mean", "sun_mean"]:
        out = v[:, r]
    else:
        l = np.maximum(0, r - 1)
        alpha = ((target[:last] - hours[l]) / np.maximum(1, hours[r] - hours[l])).astype("f")
        out = v[:, l] + (v[:, r] - v[:, l]) * alpha[None, :, None]
    idx = i["map"][77:] if visit else i["map"][:77]
    return out[idx].transpose(0, 2, 1)


def replace(a, z, u, name, mode):
    run = int(a["runs"][u])
    age = int(a["slotutc"][u] - 48 * run)
    assert supported(name, mode, run)
    n = int(meta(name)["members"])
    base = np.repeat(z[:, None], n, axis=1)
    for c, k in enumerate(a["fields"], 1):
        if k not in VARS:
            continue
        w = paths(name, mode, k, run, age, len(z) == 31, z.shape[-1])
        horizon = w.shape[-1]
        base[:, :, c, :horizon] = w
        base[:, :, c, horizon:] = np.nan
        assert np.isfinite(w).all()
    if name != "hindcast":
        assert horizon == z.shape[-1]
    return base, horizon


def directory(key, name, mode, off, b):
    return WX / "demand" / key / (name + "_" + mode) / str(off) / str(b)
