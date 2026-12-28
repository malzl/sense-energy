"""Reduce per-date sufficient statistics. Resample whole 14-day blocks across all units."""

import os
import sys
import time
import traceback
from functools import lru_cache

import numpy as np
import pandas as pd
from dispatch import ALL, COV
from grid import DEST, END, SCHEDULE, P, load
from hierarchy import METHODS
from models import PEERS
from run import TASKS
from stream import PREFIX, RAM
from verify import BINS, L

OUTPUT = DEST / "scores"
OUTPUT.mkdir(exist_ok=True)
B = 3999


@lru_cache(maxsize=3)
def meta(visit):
    return load("visit" if visit else "main")


def publish(df, path):
    temp = path.with_suffix(f".{os.getpid()}.part.csv")
    df.to_csv(temp, index=False, float_format="%.8g")
    temp.replace(path)


def read(path, keys=None):
    if not path.exists():
        return np.empty(0, int), None
    files = sorted(path.glob("[0-9]*.npz"))
    if not files:
        return np.empty(0, int), None
    ids, arrays = [], []
    extras = {}
    daily = []
    for p in files:
        with np.load(p) as f:
            ids.append(int(p.stem))
            arrays.append(f["scores"])
            if keys is not None:
                for k in keys:
                    if k in f.files:
                        v = f[k]
                        if k == "daily":
                            daily.append(v)
                        elif k == "p":
                            extras[k] = v
                        elif k not in extras:
                            extras[k] = v.astype(float)
                        else:
                            extras[k] += v
    x = np.stack(arrays)
    if keys is None:
        return np.array(ids), x
    if daily:
        extras["daily"] = np.stack(daily)
    return np.array(ids), x, extras


def average(s):
    return np.divide(
        s[..., 1:],
        s[..., :1],
        out=np.full_like(s[..., 1:], np.nan, dtype="d"),
        where=s[..., :1] > 0,
    )


def confidence(ids, x):
    """x[day,unit,schedule,horizon,{count,loss,...}]. Fixed site portfolio."""
    block = (ids - ids.min()) // (48 * 14)
    n = 1 + block.max()
    folded = np.zeros((n, *x.shape[1:4], 2), "d")
    np.add.at(folded, block, x[..., :2])
    enough = (folded[..., 0].sum(1) > 0).sum(0) >= 8
    bounds = np.full((2, *x.shape[2:4]), np.nan)
    if not enough.any():
        return bounds
    w = np.random.default_rng(20261221).exponential(size=(B, n))
    # Exact within-unit numerator and denominator in every common block replicate.
    for i in range(x.shape[2]):
        unit = folded[:, :, i]
        wt = (w @ unit.reshape(n, -1)).reshape(B, *unit.shape[1:])
        v = average(wt)[..., 0]
        m = np.nansum(v, 1) / np.maximum(1, np.isfinite(v).sum(1))
        bounds[:, i] = np.quantile(m, [0.025, 0.975], axis=0)
    bounds[:, ~enough] = np.nan
    return bounds


def rows_for(name, ids, x, levels, lead_names, scale, comparison="", unit="site", profile=True):
    rows = []
    totals = x.sum(axis=0, dtype="d")
    vals = average(totals)
    w = confidence(ids, x)
    raw = vals[..., 0] * scale[:, None, None]
    for i, c in enumerate(levels):
        for j, h in enumerate(lead_names):
            sel = totals[:, i, j, 0] > 0
            if not sel.any():
                continue
            avg = vals[sel, i, j].mean(0)
            n = totals[sel, i, j, 0].sum()
            row = dict(
                model=name,
                reference=comparison,
                unit=unit,
                refresh_minutes=c,
                lead=h,
                units=int(sel.sum()),
                baskets=int((x[:, :, i, j, 0].sum(1) > 0).sum()),
                forecasts=int(n),
                crps_pct=100 * avg[0],
                lo95=100 * w[0, i, j],
                hi95=100 * w[1, i, j],
                crps_kw=2 * raw[sel, i, j].mean(),
                mae_pct=100 * avg[1],
                bias_pct=100 * avg[2],
                coverage80=100 * avg[3],
                width80_pct=100 * avg[4],
            )
            if profile and len(avg) >= 12:
                row.update(
                    twcrps95_pct=100 * avg[5],
                    brier95=avg[6],
                    event_rate=avg[7],
                    mean_p95=avg[8],
                    coverage50=100 * avg[9],
                    coverage90=100 * avg[10],
                )
            if not profile and len(avg) >= 14:
                for idx, p in enumerate([90, 95, 99]):
                    row.update(
                        {
                            f"twcrps{p}_pct": 100 * avg[5 + 3 * idx],
                            f"brier{p}": avg[6 + 3 * idx],
                            f"event{p}": avg[7 + 3 * idx],
                        }
                    )
            rows.append(row)
    return rows


def compare(name, ref, ids, x, jds, z, levels, leads, scale, unit="site"):
    common, ii, jj = np.intersect1d(ids, jds, return_indices=True)
    if not len(common):
        return []
    ok = np.array_equal(x[ii, ..., 0], z[jj, ..., 0])
    if not ok:
        raise ValueError(f"{name} and {ref}: unmatched counts")
    v = x[ii].copy()
    v[..., 1:] -= z[jj, ..., 1:]
    return rows_for(name, common, v, levels, leads, scale, ref, unit)


def comparator(key):
    if key.startswith("strict_"):
        _, axis, weeks, arm = key.split("_")
        if arm in ["visits", "stale"]:
            return f"strict_{axis}_{weeks}_visit"
        if axis != "all":
            return f"strict_all_{weeks}_{arm}"
        if arm == "control":
            return f"strict_all_{weeks}_calendar"
        return key
    if key.startswith(("full_", "rotate_")):
        prefix, model = key.split("_", 1)
        if model in COV:
            base = "visit"
        elif model.endswith("temp") or model in ["solar", "rich"]:
            base = "temperature"
        elif model in ["temperature", "normal"]:
            base = "flag"
        elif model.startswith("chronos2"):
            base = "c2"
        elif model.startswith("base"):
            base = "base"
        else:
            base = "large"
        return prefix + "_" + base
    if key in COV:
        return "visit"
    if key.startswith(("trust_", "site_")):
        return "all_" + key.split("_", 1)[1]
    if key in PEERS + [
        "solar",
        "deg",
        "ensemble",
        "ifs",
        "precip",
        "wind",
        "humidity",
        "net",
        "weather",
        "air",
        "beds",
        "traffic",
        "pollen",
        "full",
    ]:
        return "control"
    return {
        "combined": "full",
        "lags": "precip",
        "control": "calendar",
        "normal": "calendar",
        "estate": "type",
        "type": "calendar",
        "time": "uni",
        "calendar": "time",
        "refit": "calendar",
        "holidaykde": "kde",
    }.get(key, "ewma")


def reduce(name, grouped=False):
    base = RAM / ("hierarchy" if grouped else "scores")
    ids, x, extra = read(base / name, ["rank", "regime", "lead", "p", "daily"])
    scale = meta(name.split("_")[-1] in COV)["scale"]
    path = OUTPUT / (("grouped_" if grouped else "") + name + ".csv")
    rows = []
    ref = "direct" if grouped else comparator(name)
    jds, z = read(base / ref) if name != ref else ([], None)
    cadence = SCHEDULE * 30
    if grouped:
        a = meta(False)
        nodes = load("nodes")
        scale = nodes["s"] @ np.nanmean(nodes["y"][slice(*a["split"][:2]), :84], axis=0)
        for group in np.unique(nodes["labels"]):
            select = nodes["labels"] == group
            labs = [f"elapsed_day_{i}" for i in range(1, 8)]
            rows.extend(rows_for(name, ids, x[:, select], cadence, labs, scale[select], unit=group))
            if z is not None:
                rows.extend(
                    compare(
                        name,
                        ref,
                        ids,
                        x[:, select],
                        jds,
                        z[:, select],
                        cadence,
                        labs,
                        scale[select],
                        group,
                    )
                )
    else:
        labs = [f"{i / 2:g}-{j / 2:g}h" for i, j in zip(BINS[:-1], BINS[1:], strict=True)] + [
            f"calendar_day_{i}" for i in range(1, 8)
        ]
        labels = [*labs]
        rows = rows_for(name, ids, x, cadence, labs, scale)
        for r in rows:
            if r["lead"].startswith("calendar"):
                r["refresh_minutes"] = "16:30"
        if z is not None:
            pair = compare(name, ref, ids, x, jds, z, cadence, labs, scale)
            for r in pair:
                if r["lead"].startswith("calendar"):
                    r["refresh_minutes"] = "16:30"
            rows.extend(pair)
        # Within-model update effect for identical targets and decision times.
        s = x[:, :, :5, :L].copy()
        assert np.all(s[..., 0] == x[:, :, 5:6, :L, 0])
        s[..., 1:] -= x[:, :, 5:6, :L, 1:]
        rows.extend(rows_for(name, ids, s, cadence[:5], labs[:L], scale, "same_model_24h"))
        p = extra.get("p", P)
        rank = extra["rank"].cumsum(-1)
        den = x[..., 0].sum((0, 1), dtype="d")
        reliability = np.divide(
            rank, den[:, :, None], out=np.full_like(rank, np.nan), where=den[:, :, None] > 0
        )
        dr = []
        for i, j in zip(*np.where(den > 0), strict=True):
            dr.append(
                [cadence[i] if j < L else "16:30", labels[j], int(den[i, j]), *reliability[i, j]]
            )
        publish(
            pd.DataFrame(dr, columns=["refresh_minutes", "lead", "n"] + [f"q{v:g}" for v in p]),
            path.with_suffix(".reliability.csv"),
        )
        ld = extra["lead"]
        lead = np.column_stack(
            (
                np.repeat(cadence, 336),
                np.tile(np.arange(1, 337) / 2, 6),
                ld[:, :, 0].ravel(),
                100 * average(ld).reshape(-1, 5),
            )
        )
        publish(
            pd.DataFrame(
                lead,
                columns=[
                    "refresh_minutes",
                    "lead_h",
                    "n",
                    "crps_pct",
                    "mae_pct",
                    "bias_pct",
                    "cover80",
                    "width_pct",
                ],
            ),
            path.with_suffix(".lead.csv"),
        )
        rg = extra["regime"]
        ind = np.column_stack(np.where(rg[..., 0] > 0))
        v = rg[tuple(ind.T)]
        frame = np.column_stack(
            (cadence[ind[:, 0]], ind[:, 1] + 1, ind[:, 2], v[:, 0], 100 * average(v))
        )
        publish(
            pd.DataFrame(
                frame,
                columns=[
                    "refresh_minutes",
                    "day",
                    "stratum",
                    "n",
                    "crps_pct",
                    "mae_pct",
                    "bias_pct",
                    "cover80",
                    "width_pct",
                ],
            ),
            path.with_suffix(".strata.csv"),
        )
        if "daily" in extra:
            for k, unit in enumerate(["mean_24h", "maximum", "minimum"]):
                # sum is measured in site mean half-hours. Convert to mean 24 h power.
                v = extra["daily"][..., k, :].copy()
                if k == 0:
                    v[..., [1, 2, 3, 5, 6, 9, 12]] /= 48
                rows.extend(
                    rows_for(
                        name,
                        ids,
                        v,
                        cadence,
                        [f"next_day_{i}" for i in range(1, 8)],
                        scale,
                        unit=unit,
                        profile=False,
                    )
                )
    result = pd.DataFrame(rows)
    result["processed_baskets"] = len(ids)
    publish(result, path)
    return len(ids)


def status():
    records = []
    from extensions import ARMS

    for collection, keys in [
        ("scores", TASKS),
        ("hierarchy", METHODS),
        ("scores", ["strict_" + k for k in ARMS]),
        ("scores", ["rotate_" + k for k in ALL]),
        ("scores", ["full_" + k for k in ALL]),
    ]:
        for key in keys:
            v = key.split("_")[-1] in COV
            expected = len(meta(v)["anchors"])
            folder = RAM / collection / key
            done = len(list(folder.glob("[0-9]*.npz")))
            records.append(
                dict(
                    collection=collection,
                    arm=key,
                    baskets=done,
                    planned=expected,
                    complete=done == expected,
                )
            )
    df = pd.DataFrame(records)
    publish(df, DEST / "progress.csv")
    public = []
    for k in ALL:
        folder = RAM / "native" / k
        ready = sum(1 for _ in folder.glob("*/[0-9][0-9].npz"))
        public.append(dict(arm=k, issued=ready, planned=len(meta(k in COV)["anchors"]) * 48))
    publish(pd.DataFrame(public), DEST / "gpu_progress.csv")
    print(
        time.strftime("%FT%TZ", time.gmtime()),
        "baskets",
        df.baskets.sum(),
        "completed arms",
        df.complete.sum(),
        "forecast archive",
        len(list(PREFIX.glob("[0-9]*.npz"))),
        flush=True,
    )
    return df


def loop():
    seen = {}
    while True:
        t = time.time()
        table = status()
        final = t >= END + 180
        for row in table.itertuples():
            key = row.collection, row.arm
            if not row.baskets or seen.get(key, 0) == row.baskets and not final:
                continue
            if not (
                row.complete
                or final
                or row.baskets >= max(10, seen.get(key, 0) * 2)
                or row.arm.startswith(("full_", "rotate_"))
            ):
                continue
            try:
                seen[key] = reduce(row.arm, row.collection == "hierarchy")
            except Exception:
                print(row.arm, "FAILED", traceback.format_exc(), flush=True)
        if final:
            print("Final aggregation complete", flush=True)
            return
        time.sleep(max(15, 240 - (time.time() - t)))


if __name__ == "__main__":
    if "--watch" in sys.argv:
        loop()
    else:
        status()
        for k in sys.argv[1:]:
            print(k, reduce(k, k in METHODS), flush=True)
