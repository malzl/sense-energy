"""Fresh issues only, slowest cadence first. No carried-forward forecasts.

    .venv/bin/python code/scripts/hospital_rolling/cadence_scores.py --keys large --minutes 1440
    .venv/bin/python code/scripts/hospital_rolling/cadence_scores.py --watch
    .venv/bin/python code/scripts/hospital_rolling/cadence_scores.py --cpu --minutes 1440
    .venv/bin/python code/scripts/hospital_rolling/cadence_scores.py --period full --watch

Each atomic checkpoint belongs to a single actual issue, regardless of cadence.
The 1440-minute report also gives the seven local calendar dates following 16:30,
separate from elapsed half-hours. Historical availability is assessed only at issue.
Publish only once all required fresh issues are scored. The CPU replay writes matching
issue checkpoints. Its --cpu reports read these checkpoints without fitting models.
The optional full-period run independently rescores the four six-hourly issues.
It may use the same raw forecast as a test arm, but its targets extend outside the
test dates. It never uses the test-only score file, including for overlapping issues.
"""

import argparse
import json
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from dispatch import CADENCES, COV, DAILY
from frozen import SPECS
from grid import DEST, HALF, PRIV, H, P, load
from numba import njit
from stream import RAM
from summarise import confidence, publish
from verify import exact

# isort: split
from foundation import snapshot

CACHE = RAM / "cadence_scores"
OUT = DEST / "cadence_scores"
SITE = PRIV / "cadence_scores"
FULL_CACHE = RAM / "cadence_scores_full"
FULL_OUT = DEST / "cadence_scores_full"
FULL_SITE = PRIV / "cadence_scores_full"
MINUTES = [30 * c for c in CADENCES if c >= 12]  # 24 h, 12 h, 6 h only.
FIELDS = ("n", "crps", "mae", "bias", "coverage50", "coverage80", "coverage90", "width80")


@lru_cache(maxsize=4)
def panel(visit, full=False):
    if full:
        from periods import period_panel

        return period_panel(visit)
    return load("visit" if visit else "main")


@lru_cache(maxsize=3)
def schema(family):
    s = snapshot(family)
    p = np.array(json.loads((s / "config.json").read_text())["chronos_config"]["quantiles"])
    if family == "chronos2":
        assert len(p) == 21
    else:
        np.testing.assert_array_equal(p, P)
    return s.name, p


def window_labels(a, minutes, full=False):
    """Local calendar bounds, inclusive. The first scheduled issue can precede the target window."""
    bounds = a.get("test_split", a["split"])
    labels = {"period": "full" if full else "test"}
    for label, (start, stop) in zip(
        ("estimation", "validation", "test", "target"),
        (*bounds.reshape(3, 2), a["split"][-2:]),
        strict=True,
    ):
        labels[f"{label}_start"] = pd.Timestamp(a["wall"][start]).date().isoformat()
        labels[f"{label}_end"] = pd.Timestamp(a["wall"][stop - 1]).date().isoformat()
    labels["first_issue"] = pd.Timestamp(a["wall"][a["anchors"][0]]).isoformat()
    last = a["anchors"][-1] + 48 - minutes // 30
    labels["last_issue"] = pd.Timestamp(a["wall"][last]).isoformat()
    return labels


@njit(cache=True)
def _values(obs, q, p):
    cuts = np.array([np.searchsorted(p, v) for v in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)])
    crps = np.full(obs.shape, np.nan, np.float32)
    error = np.full_like(crps, np.nan)
    width = np.full_like(crps, np.nan)
    covered = np.zeros(obs.shape, np.uint8)
    ranks = np.zeros((336, len(p)), np.int32)
    for i in range(len(obs)):
        for h in range(obs.shape[1]):
            y = obs[i, h]
            if not np.isfinite(y):
                continue
            x = q[i, h]
            crps[i, h] = exact(x, p, y, x[-1])[0]
            error[i, h] = x[cuts[3]] - y
            width[i, h] = x[cuts[5]] - x[cuts[1]]
            covered[i, h] = (
                int(x[cuts[2]] <= y <= x[cuts[4]])
                + 2 * int(x[cuts[1]] <= y <= x[cuts[5]])
                + 4 * int(x[cuts[0]] <= y <= x[cuts[6]])
            )
            if h < 336:
                k = np.searchsorted(x, y)
                if k < len(p):
                    ranks[h, k] += 1
    return crps, error, width, covered, ranks


def fields(crps, error, width, covered):
    v = np.stack(
        (
            np.isfinite(error),
            crps,
            abs(error),
            error,
            covered & 1,
            (covered & 2) != 0,
            (covered & 4) != 0,
            width,
        ),
        axis=-1,
    )
    return np.nan_to_num(v, copy=False)


def score_fresh(a, origin, q, p=P):
    """q[site,lead,prob] is normalised by the historical site mean. Sign = median minus truth."""
    p = np.asarray(p)
    fixed = origin % 48 == 33
    stop = 351 if fixed else 336
    n = len(a["scale"])
    assert q.shape[0] == n and q.shape[1] >= stop and q.shape[2] == len(p)
    assert np.isin([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], p).all() and (np.diff(p) > 0).all()
    q = q[:, :stop]
    # Some earlier issues precede the first meter reading at individual sites.
    # Only ineligible rows can be missing. Every scored forecast must be complete.
    eligible = a["ok"][origin]
    assert (np.isfinite(q).all(axis=(1, 2)) | ~eligible).all()
    assert ((q[..., 1:] >= q[..., :-1]).all(axis=(1, 2)) | ~eligible).all()
    start, end = a["split"][-2:]
    idx = np.arange(origin, origin + stop)
    t = idx.clip(max=end - 1)
    valid = (idx >= start) & (idx < end) & (a["clock"][t] == a["clock"][origin - 1])
    assert np.all(a["utc"][t[valid]] == a["utc"][origin] + (idx[valid] - origin) * HALF)
    obs = np.where(valid[:, None] & eligible, a["y"][t], np.nan)
    obs /= a["scale"]
    x, e, w, cov, ranks = _values(obs.T, q, p)
    result = dict(
        crps=x[:, :336],
        residual=e[:, :336],
        width80=w[:, :336],
        covered=cov[:, :336],
        rank=ranks,
        split=a["split"],
    )
    if fixed:
        result["calendar"] = fields(x, e, w, cov)[:, 15:351].reshape(n, 7, 48, -1).sum(axis=2)
    return result


def path_for(key, b, u, full=False):
    return (FULL_CACHE if full else CACHE) / key / str(b) / f"{u:02d}.npz"


def atomic(path, **records):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez_compressed(tmp, **records)
    tmp.replace(path)


def write_issue(key, b, u, data, full=False):
    atomic(path_for(key, b, u, full), origin=int(b) + int(u), **data)


def collect(key, a, b, u, full=False):
    if path_for(key, b, u, full).is_file():
        return True
    if key.startswith("cpu_"):
        return False
    src = RAM / "native" / key / str(b) / f"{u:02d}.npz"
    if not src.is_file():
        return False
    revision, p = schema(SPECS[key][0])
    with np.load(src) as f:
        assert f["origin"].item() == b + u and f["revision"].item() == revision
        np.testing.assert_array_equal(f["p"], p)
        q = f["q"]
        assert q.shape == (len(a["scale"]), H, len(p))
    q = (q / a["scale"][:, None, None]).astype("f")
    write_issue(key, b, u, score_fresh(a, int(b + u), q, p), full)
    return True


def summarise(blocks, a, key, minutes, visit, labels):
    # Reuse 3,999 common exponential weights over 14-day calendar blocks.
    ids = a["anchors"].min() + 14 * 48 * np.arange(len(blocks))
    bounds = []
    for left in range(0, len(labels), 12):
        ci = confidence(ids, blocks[:, :, None, left : left + 12, :2])
        bounds.append(ci[:, 0])
    lo, hi = np.concatenate(bounds, axis=1)
    totals = blocks.sum(axis=0)
    n = totals[..., 0]
    values = np.divide(
        totals[..., 1:],
        n[..., None],
        out=np.full_like(totals[..., 1:], np.nan),
        where=n[..., None] > 0,
    )
    means = np.nanmean(values, axis=0)
    kw = 2 * np.nanmean(values[:, :, :3] * a["scale"][:, None, None], axis=0)
    frame = pd.DataFrame(
        dict(
            model=key,
            cohort="visit" if visit else "main",
            refresh_minutes=minutes,
            lead=labels,
            sites=(n > 0).sum(0),
            forecasts=n.sum(0).astype(int),
            lo95=100 * lo,
            hi95=100 * hi,
        )
    )
    for j, k in enumerate(FIELDS[1:]):
        frame[k + "_pct"] = 100 * means[:, j]
    for j, k in enumerate(FIELDS[1:4]):
        frame[k + "_kw"] = kw[:, j]
    output = dict(n=n.astype(np.int32), **{k: values[..., j] for j, k in enumerate(FIELDS[1:])})
    return frame, output


def report(key, minutes, a, visit, out, full=False):
    step = minutes // 30
    labels = window_labels(a, minutes, full)
    p = P if key.startswith("cpu_") else schema(SPECS[key][0])[1]
    ids = (a["anchors"] - a["anchors"].min()) // (48 * 14)
    blocks = np.zeros((ids.max() + 1, len(a["scale"]), 336, len(FIELDS)))
    dates = np.zeros_like(blocks[:, :, :7])
    rank = np.zeros((336, len(p)), np.int64)
    for b, i in zip(a["anchors"], ids, strict=True):
        for u in range(0, 48, step):
            with np.load(path_for(key, b, u, full)) as f:
                assert f["origin"].item() == b + u
                if not np.array_equal(f["split"], a["split"]):
                    raise ValueError(f"Earlier split in score cache for {key} {b} {u}")
                blocks[i] += fields(f["crps"], f["residual"], f["width80"], f["covered"])
                rank += f["rank"]
                if u == 0 and step == 48:
                    dates[i] += f["calendar"]
    frame, site = summarise(blocks, a, key, minutes, visit, np.arange(1, 337) / 2)
    frame["lead_kind"] = "elapsed_hours"
    rank = rank.cumsum(axis=-1)
    den = frame.forecasts.to_numpy()[:, None]
    rel = np.divide(rank, den, out=np.full_like(rank, np.nan, dtype=float), where=den > 0)
    reliability = pd.DataFrame(rel, columns=[f"q{v:g}" for v in p])
    reliability.insert(0, "n", den[:, 0])
    reliability.insert(0, "lead_h", frame.lead)
    reliability = reliability.assign(**labels)
    publish(reliability, out.with_suffix(".reliability.csv"))
    if step == 48:
        calendar, _ = summarise(dates, a, key, minutes, visit, np.arange(1, 8))
        calendar["lead_kind"] = "calendar_day"
        frame = pd.concat([frame, calendar], ignore_index=True)
    frame["issues"] = len(a["anchors"]) * (48 // step)
    frame["decision_dates"] = len(a["anchors"])
    frame["levels"] = len(p)
    frame = frame.assign(**labels)
    if full and key == "normal":
        frame["temperature_availability"] = (
            "Holiday only until prior-year temperature history is available"
        )
    atomic(
        (FULL_SITE if full else SITE) / f"{key}_{minutes}.npz",
        scale=a["scale"],
        p=p,
        lead_h=np.arange(1, 337) / 2,
        anchors=a["anchors"],
        split=a["split"],
        **labels,
        **site,
    )
    publish(frame, out)
    print("Published", out, flush=True)


def run_pass(keys, minutes, full=False):
    if full and (minutes != [360] or any(key.startswith("cpu_") for key in keys)):
        raise ValueError("Full-period scores use only six-hourly foundation model issues")
    for interval in minutes:
        c = interval // 30
        complete = True
        for key in keys:
            visit = key.removeprefix("cpu_") in COV
            a = panel(visit, full)
            dates = len(a["anchors"])
            out = (FULL_OUT if full else OUT) / f"{key}_{interval}.csv"
            site = (FULL_SITE if full else SITE) / f"{key}_{interval}.npz"
            if out.exists() and site.exists():
                with np.load(site) as f:
                    if (
                        "split" in f.files
                        and np.array_equal(f["split"], a["split"])
                        and np.array_equal(f["anchors"], a["anchors"])
                        and np.array_equal(f["scale"], a["scale"])
                    ):
                        continue
            n = 0
            done = 0
            for b in a["anchors"]:
                count = sum(collect(key, a, b, u, full) for u in range(0, 48, c))
                n += count
                done += count == 48 // c
            log = dict(
                model=key,
                refresh_minutes=interval,
                dates=done,
                planned_dates=dates,
                issues=n,
                planned_issues=dates * (48 // c),
                complete=done == dates,
                **window_labels(a, interval, full),
            )
            publish(pd.DataFrame([log]), out.with_suffix(".progress.csv"))
            print(time.strftime("%FT%TZ", time.gmtime()), log, flush=True)
            if done != dates:
                complete = False
                continue
            report(key, interval, a, visit, out, full)
        if not complete:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--period", choices=("test", "full"), default="test")
    parser.add_argument("--minutes", type=int, nargs="+", choices=MINUTES)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll", type=int, default=60)
    args = parser.parse_args()
    if not RAM.is_dir() or RAM.stat().st_mode & 0o077:
        raise RuntimeError("Run on host with existing private rolling cache")
    full = args.period == "full"
    if full and (args.cpu or (args.minutes and args.minutes != [360])):
        parser.error("--period full applies only to six-hourly foundation model issues")
    (FULL_OUT if full else OUT).mkdir(exist_ok=True)
    os.umask(0o077)
    allowed = DAILY
    if args.cpu:
        from cpu_residuals import ARMS

        allowed = ARMS
    keys = args.keys or allowed
    if not set(keys).issubset(allowed):
        parser.error(f"Choose from {allowed}")
    if args.cpu:
        keys = ["cpu_" + k for k in keys]
    minutes = [360] if full else [v for v in MINUTES if v in (args.minutes or MINUTES)]
    while not run_pass(keys, minutes, full):
        if not args.watch:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
