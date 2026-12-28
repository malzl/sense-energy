"""Aggregate reports from paired forecasts under the same observations and calendar weights."""

import fcntl
import os

import numpy as np
import pandas as pd
from demand_copulas import FIELDS as PATH_FIELDS
from demand_copulas import NAMES
from isotonic_demand import METHODS
from isotonic_source import PRIVATE
from recalibrate import FIELDS, PUBLIC, ROOT, TYPES
from recalibration_report import WEIGHT, bounds, estimates

INTERVALS = {24: [0], 12: [0, 24], 6: [0, 24, 12, 36]}


def collect_iso(key, refresh):
    ref, values, events, pit = 0, 0, 0, 0
    for u in INTERVALS[refresh]:
        name = f"{key}_{u:02d}.npz"
        with np.load(PRIVATE / "isotonic" / name) as f, np.load(ROOT / name) as z:
            assert f["offset"] == u and tuple(f["methods"]) == METHODS
            np.testing.assert_array_equal(f["anchors"], z["anchors"])
            np.testing.assert_array_equal(f["split"], z["split"])
            np.testing.assert_array_equal(f["levels"], z["levels"])
            assert tuple(f["fields"]) == tuple(z["fields"]) == FIELDS
            assert tuple(z["methods"]) == TYPES
            assert TYPES[1:4] == ("pooled", "site", "clock")
            assert METHODS == ("iso_pool", "iso_site", "iso_clock")
            original = z["blocks"]
            ref = ref + original[0]
            pit = pit + original[1:4, ..., 1]
            values = values + f["blocks"]
            events = events + f["event"]
    x = np.concatenate([ref[None], values])
    rows = []
    for d in [7, *range(7)]:
        sums = x.sum(3) if d == 7 else x[:, :, :, d]
        ev = events.sum(2) if d == 7 else events[:, :, d]
        n = sums[0, ..., 0]
        np.testing.assert_allclose(sums[0, ..., 9], ev[..., 0], rtol=1e-5, atol=2e-6)
        valid = n.sum(0) > 0
        raw = (sums[0, ..., 1:] * WEIGHT).sum(0)[valid] / n.sum(0)[valid, None]
        for j, method in enumerate(["original", *METHODS, "iso_event95"]):
            select = ["crps", "coverage80", "twcrps95", "brier95"] if j != 4 else ["brier95"]
            cols = [FIELDS.index(k) for k in select]
            case = ev[..., 1:2] if j == 4 else sums[j, ..., 1:] * WEIGHT
            points = case.sum(0)[valid] / n.sum(0)[valid, None]
            row = dict(
                key=key,
                refresh_h=refresh,
                period="week" if d == 7 else f"day_{d + 1}",
                method=method,
                sites=len(points),
                cases=int(n.sum()),
            )
            if j == 4:
                row["prob95"] = 100 * (ev[..., 2].sum(0)[valid] / n.sum(0)[valid]).mean()
                row["event95"] = raw[:, FIELDS.index("event95")].mean()
            else:
                row.update(zip(FIELDS, points.mean(0), strict=True))
            if 1 <= j <= 3:
                # Compare like with like. Keep sites, issue blocks and pooling fixed.
                prior = pit[j - 1].sum(2) if d == 7 else pit[j - 1, :, :, d]
                gains = (sums[j, ..., 1] - prior) * 100.0
                changes = gains.sum(0)[valid] / n.sum(0)[valid]
                row["pit_reference"] = TYPES[j]
                row["delta_crps_vs_pit"] = changes.mean()
                row["improved_crps_vs_pit"] = int((changes < 0).sum())
                if d in (0, 6, 7):
                    _, sims = estimates(n, gains[..., None])
                    bounds(row, "delta_crps_vs_pit", sims[:, 0])
            if d in (0, 6, 7):
                _, draws = estimates(n, case if j == 4 else case[..., cols])
                if not j:
                    reference = draws
            for i, k in enumerate(select):
                metric = FIELDS.index(k)
                delta = points[:, i if j == 4 else metric] - raw[:, metric]
                row[k] = points[:, i if j == 4 else metric].mean()
                row["delta_" + k] = delta.mean()
                row["improved_" + k] = int((delta < 0).sum()) if k != "coverage80" else np.nan
                if d in (0, 6, 7):
                    bounds(row, k, draws[:, i])
                    bounds(row, "delta_" + k, draws[:, i] - reference[:, -1 if j == 4 else i])
            rows.append(row)
    return rows


def collect_paths(key, refresh, window, folder):
    matrices = []
    for u in INTERVALS[refresh]:
        with np.load(folder / f"{key}_{u:02d}_{window}.npz") as f:
            assert tuple(f["methods"]) == NAMES and tuple(f["fields"]) == PATH_FIELDS
            assert int(f["offset"]) == u
            matrices.append((f["counts"], f["blocks"], f["history"]))
    rows = []
    for support in ["all", "mature"]:
        n, total = 0, 0
        for counts, sums, history in matrices:
            mask = history >= 14 if support == "mature" else np.ones(counts.shape, bool)
            n = n + counts * mask
            total = total + sums * mask[..., None, None]
        # All rows are reported. Bound contrasts against the same history-supported cases.
        if not n.sum():
            continue
        take = n.sum(0) > 0
        points = total.sum(0)[take] / n.sum(0)[take, None, None]
        columns = [0, 4, 5, 9, 10]
        if support == "mature":
            _, rep = estimates(n, total[:, :, :, columns].reshape(*n.shape, -1))
            rep = rep.reshape(len(rep), len(NAMES), len(columns))
        for j, method in enumerate(NAMES):
            row = dict(
                key=key,
                refresh_h=refresh,
                window="next_date" if window == 0 else f"day_{window}",
                energy="noon_to_18" if window == 0 else "24h",
                support=support,
                method=method,
                sites=int(take.sum()),
                site_days=int(n.sum()),
            )
            row.update(zip(PATH_FIELDS, points[:, j].mean(0), strict=True))
            for m, k in enumerate(columns):
                name = PATH_FIELDS[k]
                if support == "mature":
                    bounds(row, name, rep[:, j, m])
                for ref in ["independent", "gaussian", "error_shuffle"]:
                    idx = NAMES.index(ref)
                    field = f"{name}_vs_{ref}"
                    diff = points[:, j, k] - points[:, idx, k]
                    row[field] = diff.mean()
                    row[field + "_wins"] = int((diff < 0).sum())
                    if support == "mature":
                        bounds(row, field, rep[:, j, m] - rep[:, idx, m])
            rows.append(row)
    return rows


def publish(label, folder):
    tables = []
    cache = PRIVATE / "summaries"
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    suffix = "_00.npz" if label == "isotonic" else "_00_0.npz"
    for path in sorted(folder.glob("*" + suffix)):
        key = path.name[: -len(suffix)]
        for refresh, offsets in INTERVALS.items():
            for window in [-1] if label == "isotonic" else range(8):
                tag = "" if window == -1 else f"_{window}"
                sources = [folder / f"{key}_{u:02d}{tag}.npz" for u in offsets]
                if not all(p.is_file() for p in sources):
                    continue
                out = cache / f"{label}_{key}_{refresh}{tag}.csv"
                if not out.exists() or out.stat().st_mtime < max(
                    os.stat(__file__).st_mtime, max(p.stat().st_mtime for p in sources)
                ):
                    rows = (
                        collect_iso(key, refresh)
                        if window == -1
                        else collect_paths(key, refresh, window, folder)
                    )
                    pd.DataFrame(rows).to_csv(
                        out.with_suffix(".tmp"), index=False, float_format="%.10g"
                    )
                    out.with_suffix(".tmp").replace(out)
                    print(label, key, refresh, window, len(rows), flush=True)
                tables.append(pd.read_csv(out))
    if tables:
        destination = PUBLIC / f"{label}.csv"
        pd.concat(tables, ignore_index=True).to_csv(
            destination.with_suffix(".tmp"), index=False, float_format="%.10g"
        )
        destination.with_suffix(".tmp").replace(destination)


def paired_sums(pairs):
    n, new, old = 0, 0, 0
    for path, base in pairs:
        with np.load(path) as f, np.load(base) as b:
            for label in [
                "anchors",
                "split",
                "counts",
                "history",
                "levels",
                "methods",
                "fields",
                "offset",
                "start",
                "members",
            ]:
                np.testing.assert_array_equal(f[label], b[label])
            if str(f["version"]).startswith("iso_"):
                # The first five daily controls predate the optional sensitivity
                # arguments and use the original fixed simulation settings.
                if "seed" not in b:
                    assert base.name in {
                        f"{k}_00_0.npz" for k in ("solar", "cpu_solar", "c2", "large", "cpu_uni")
                    }
                assert f["seed"] == b.get("seed", 20261222)
                assert f["shrink"] == b.get("shrink", 0.1)
            keep = f["history"] >= 14
            n = n + f["counts"] * keep
            new = new + f["blocks"] * keep[..., None, None]
            old = old + b["blocks"] * keep[..., None, None]
    return n, new, old


def contrasts():
    """Compare a different margin or a simulation sensitivity at fixed dependence method."""
    tables = []
    for version in ["repeat", "light_shrink", "iso_pool", "iso_clock"]:
        for path in sorted((PRIVATE / version).glob("*_00_0.npz")):
            key = path.name[:-9]
            for refresh, offsets in INTERVALS.items():
                pairs = [
                    (
                        PRIVATE / version / f"{key}_{u:02d}_0.npz",
                        PRIVATE / "paths" / f"{key}_{u:02d}_0.npz",
                    )
                    for u in offsets
                ]
                paths = [p for pair in pairs for p in pair]
                if not all(p.is_file() for p in paths):
                    continue
                out = PRIVATE / "summaries" / f"sensitivity_{version}_{key}_{refresh}.csv"
                if not out.exists() or out.stat().st_mtime < max(
                    os.stat(__file__).st_mtime, max(p.stat().st_mtime for p in paths)
                ):
                    n, new, old = paired_sums(pairs)
                    if not n.sum():
                        continue
                    rows = []
                    valid = n.sum(0) > 0
                    for j, name in enumerate(NAMES):
                        select = [0, 2, 4, 5, 7, 9, 10]
                        fields = new[:, :, j, select]
                        ref = old[:, :, j, select]
                        site, rep = estimates(n, fields - ref)
                        row = dict(
                            key=key,
                            refresh_h=refresh,
                            variant=version,
                            method=name,
                            sites=len(site),
                            site_days=int(n.sum()),
                        )
                        for i, k in enumerate(select):
                            label = PATH_FIELDS[k]
                            row[label] = (fields[:, :, i].sum(0)[valid] / n.sum(0)[valid]).mean()
                            row["delta_" + label] = site[:, i].mean()
                            bounds(row, "delta_" + label, rep[:, i])
                        rows.append(row)
                    pd.DataFrame(rows).to_csv(
                        out.with_suffix(".tmp"), index=False, float_format="%.10g"
                    )
                    out.with_suffix(".tmp").replace(out)
                    print(version, key, refresh, "matched", flush=True)
                tables.append(pd.read_csv(out))
    if tables:
        dest = PUBLIC / "copula_checks.csv"
        pd.concat(tables, ignore_index=True).to_csv(
            dest.with_suffix(".tmp"), index=False, float_format="%.10g"
        )
        dest.with_suffix(".tmp").replace(dest)


def main():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, mode=0o700, exist_ok=True)
    with open(PRIVATE / "reports.lock", "a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        publish("copulas", PRIVATE / "paths")
        publish("isotonic", PRIVATE / "isotonic")
        contrasts()


if __name__ == "__main__":
    main()
