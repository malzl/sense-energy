"""One forward pass with four EMOS/ECC weather covariates per variable, no raw fallback."""

import argparse, fcntl, os, shutil, time
import numpy as np
from grid import load, save, HALF, H
from frozen import SPECS, information, values, get_model
from foundation import snapshot
import json
from ensemble_paths import KEYS, VISITS, OFFSET, VARS
from ensemble_source import WX, DAYS
from ensemble_gpu import predict
from stream import RAM

WX4 = WX / "ifs4"
OUTPUT = WX4 / "load"
TEMP = RAM / "ifs4"


def issue_offsets(hours):
    """Offsets in half-hours from 16:30 local. Never change the forecast horizon."""
    if hours not in (24, 12, 6):
        raise ValueError("IFS4_REFRESH_HOURS must be 24, 12 or 6")
    return tuple(OFFSET[: 24 // hours])


REFRESH_HOURS = int(os.environ.get("IFS4_REFRESH_HOURS", "24"))
RUN_OFFSETS = issue_offsets(REFRESH_HOURS)


def make(key, style="four"):
    panel = "visit" if key in VISITS else "main"
    a = load(panel)
    a["start"] = np.isfinite(a["y"]).argmax(0)
    a["slotutc"] = (a["utc"] - a["wall"][0]) // HALF
    a["runs"] = (a["slotutc"] - 16) // 48
    slots = np.arange(len(a["hist"]))
    idx = np.load(WX4 / "info.npz")["map"]
    idx = idx[77:] if panel == "visit" else idx[:77]
    channels = {}
    for k in information(a, SPECS[key][2]):
        if k not in VARS:
            channels[k] = (k, None)
            continue
        with np.load(WX4 / (k + "_fit.npz")) as f:
            warm = int(f["warm"])
            assert int(f["lag"]) == 100 and np.all(f["theta"][:, 4] + 100 <= f["theta"][:, 1])
        x = np.load(WX4 / (k + "_ecc.npy"), mmap_mode="r")
        assert x.shape == (len(DAYS), 40, 38, 4)
        if style == "mean" or (style == "temp4" and k != "temp"):
            series = [(k, np.mean(x, axis=-1))]
        else:
            series = [(k + "_" + str(i + 1), x[:, :, :, i]) for i in range(4)]
        for label, s in series:
            v = np.full((len(x), len(idx), 39), np.nan, dtype="f")
            v[warm:, :, 1:] = s[warm:, idx]
            channels[label] = (k, v)
    a["channels"] = channels
    a["warm"] = warm
    a["fields"] = list(channels)
    a["past"] = {}
    for label, (k, v) in channels.items():
        a["cov"] = {k: v}
        a["past"][label] = values(a, k, slots, a["runs"])
        if v is not None:
            assert np.isnan(a["past"][label][a["runs"] < warm]).all()
            assert np.isfinite(a["past"][label][a["runs"] >= warm]).all()
    del a["cov"]
    return a


def prepare(a, key, u):
    ctx = SPECS[key][1]
    start = max(0, u - ctx)
    n = len(a["scale"])
    x = np.empty((n, len(a["fields"]) + 1, u - start), "f")
    z = np.full((n, x.shape[1], H), np.nan, "f")
    x[:, 0] = a["hist"][start:u].T
    x[:, 0][np.arange(start, u)[None, :] < a["start"][:, None]] = np.nan
    slots = np.arange(u, u + H)
    run = a["runs"][u]
    assert 16 <= a["slotutc"][u] - 48 * run < 64
    for j, (label, (k, v)) in enumerate(a["channels"].items(), 1):
        x[:, j] = a["past"][label][start:u].T
        if k in ["visits", "stale"]:
            continue
        z[:, j] = values(dict(a, cov={k: v}), k, slots, np.full(H, run)).T
        assert np.isfinite(z[:, j]).all()
        if v is not None:
            assert (np.isfinite(x[:, j]) == (a["runs"][start:u] >= a["warm"])[None, :]).all()
    assert x.shape[-1] == min(ctx, u)
    return x, z


def audit(a, key, u, x, z):
    # Independent interpolation at issue and at the last historical point.
    idx = np.load(WX4 / "info.npz")["map"]
    idx = idx[77:] if key in VISITS else idx[:77]
    for j, (label, (k, v)) in enumerate(a["channels"].items(), 1):
        if v is None:
            continue
        f = np.load(WX4 / (k + "_ecc.npy"), mmap_mode="r")
        for t, observed in [(u - 1, x[:, j, -1]), (u, z[:, j, 0]), (u + 335, z[:, j, 335])]:
            r = a["runs"][u - 1] if t < u else a["runs"][u]
            step = int(
                a["slotutc"][min(t, len(a["hist"]) - 1)] + max(0, t - len(a["hist"]) + 1) - r * 48
            )
            block = f[r, idx]
            w = block.mean(axis=-1) if label == k else block[:, :, int(label[-1]) - 1]
            hi = (step + 11) // 12 - 1
            lo = step // 12 - 1
            expected = (
                w[:, hi]
                if k in ("rain_mean", "sun_mean")
                else w[:, lo] + (w[:, hi] - w[:, lo]) * (step % 12) / 12
            )
            np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=2e-5)
    print("input audit", key, x.shape, z.shape, a["fields"], flush=True)


def forecast(m, a, key, b, off, check=False):
    u = b + off
    x, z = prepare(a, key, u)
    if check:
        audit(a, key, u, x, z)
    q = []
    daily = []
    size = max(1, (48 if SPECS[key][0] != "chronos2" else 120) // x.shape[1])
    for i in range(0, len(x), size):
        y, d = predict(m, key, a, x[i : i + size], z[i : i + size], u, check and i == 0)
        q.append(y)
        if d is not None:
            daily.append(d)
    return np.concatenate(q), np.concatenate(daily) if daily else None


def work(key, off, style, limit, deadline):
    a = make(key, style)
    fam = SPECS[key][0]
    p = np.asarray(
        json.loads((snapshot(fam) / "config.json").read_text())["chronos_config"]["quantiles"]
    )
    assert len(p) == (21 if fam == "chronos2" else 103)
    m = None
    folder = TEMP / style / key / str(off)
    out = OUTPUT / style / key / str(off)
    folder.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for b in a["anchors"]:
        b = int(b)
        if time.time() > deadline - 130:
            return False
        path = folder / (str(b) + ".npz")
        final = out / str(b) / "scores.npz"
        if path.exists() or final.exists():
            continue
        with (folder / (str(b) + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists() or final.exists():
                continue
            if shutil.disk_usage(TEMP).free < 36 * 2**30 or shutil.disk_usage(WX).free < 34 * 2**30:
                raise OSError("working space reserve")
            if m is None:
                m = get_model(fam)
                np.testing.assert_array_equal(m.quantiles, p)
            t = time.monotonic()
            q, d = forecast(m, a, key, b, off, count == 0)
            save(
                path,
                q=q,
                p=p,
                origin=b + off,
                split=a["split"],
                **(dict(daily=d) if d is not None else {}),
            )
            print("issue", key, off, b, round(time.monotonic() - t, 3), "s", flush=True)
            count += 1
            if limit and count >= limit:
                break
    return True


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["four", "mean", "temp4"], default="mean")
    ap.add_argument("--refresh-hours", type=int, choices=[24, 12, 6], default=REFRESH_HOURS)
    ap.add_argument("--keys", nargs="+", choices=KEYS, default=KEYS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--until", type=int, required=True)
    args = ap.parse_args()
    assert os.getenv("SENSE_IFS4") == "1" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    offsets = issue_offsets(24 if args.limit else args.refresh_hours)
    print("Selected issue offsets (half-hours from 16:30)", offsets, flush=True)
    for off in offsets:
        for key in args.keys:
            if not work(key, off, args.style, args.limit, args.until):
                print("time limit, resume from last completed issue")
                return
            torch.cuda.empty_cache()


if __name__ == "__main__":
    os.umask(0o077)
    main()
