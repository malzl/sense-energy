"""Public, aggregate-only reports. All contrasts use shared calendar-block weights."""

import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from recalibrate import FIELDS, PUBLIC, ROOT, SITE, TYPES, VISITS, load

DRAWS = 3999
CI_FIELDS = ("crps", "mae", "coverage80", "width80", "twcrps95", "brier95")
WEIGHT = np.array([1.0 if k == "brier95" else 100.0 for k in FIELDS])


def estimates(n, x):
    """n[blocks,sites], x[blocks,sites,metrics] sums. Average within site first."""
    assert n.shape == x.shape[:2]
    valid = n.sum(0) > 0
    n, x = n[:, valid], x[:, valid]
    site = x.sum(0) / n.sum(0)[:, None]
    draws = np.full((DRAWS, x.shape[-1]), np.nan)
    if (n.sum(1) > 0).sum() >= 8:
        weights = np.random.default_rng(20261221).exponential(size=(DRAWS, len(n)))
        denominator = weights @ n
        for k in range(x.shape[-1]):
            draws[:, k] = ((weights @ np.ascontiguousarray(x[:, :, k])) / denominator).mean(1)
    return site, draws


def bounds(row, name, v):
    if np.isfinite(v).all():
        row[name + "_lo"], row[name + "_hi"] = np.quantile(v, [0.025, 0.975])


def report(key, groups, minutes, offsets):
    rows, rel, priv = [], [], []
    b, ranks = None, None
    for offset in offsets:
        with np.load(ROOT / f"{key}_{offset:02d}.npz") as f:
            assert tuple(f["fields"]) == FIELDS and tuple(f["methods"]) == TYPES
            if b is None:
                levels, anchors, split = f["levels"], f["anchors"], f["split"]
                b, ranks = f["blocks"], f["ranks"]
            else:
                np.testing.assert_array_equal(levels, f["levels"])
                np.testing.assert_array_equal(anchors, f["anchors"])
                np.testing.assert_array_equal(split, f["split"])
                b += f["blocks"]
                ranks += f["ranks"]
            assert f["offset"] == offset and not f["support"][0].any()
    methods = TYPES
    paths = [ROOT / "learned" / f"{key}_{u:02d}.npz" for u in offsets]
    if all(p.is_file() for p in paths):
        extra, rel_extra = 0, 0
        for path, u in zip(paths, offsets, strict=True):
            with np.load(path) as f:
                np.testing.assert_array_equal(levels, f["levels"])
                np.testing.assert_array_equal(anchors, f["anchors"])
                np.testing.assert_array_equal(split, f["split"])
                assert tuple(f["fields"]) == FIELDS and f["offset"] == u
                methods = TYPES + tuple(f["methods"])
                extra = extra + f["blocks"]
                rel_extra = rel_extra + f["ranks"]
        b = np.concatenate((b, extra))
        ranks = np.concatenate((ranks, rel_extra))
    assert np.all(b[..., 0] == b[0, ..., 0])
    assert (b[..., 0].sum((1, 2, 3)) == ranks.sum((1, 2))).all()
    source = key.removeprefix("emos_")
    with np.load(SITE / f"{source}_{minutes}.npz") as z:
        n = z["n"]
        ref = np.nansum(z["crps"] * n, axis=1)
        np.testing.assert_array_equal(n.sum(1), b[0, ..., 0].sum((0, 2)))
        if source == key:
            np.testing.assert_allclose(ref, b[0, ..., 1].sum((0, 2)), rtol=2e-6)
    for d in range(8):
        period = "week" if d == 7 else "day_" + str(d + 1)
        tally = ranks.sum(1) if d == 7 else ranks[:, d]
        for j, method in enumerate(methods):
            for p, r in zip(levels, tally[j].cumsum()[:-1] / tally[j].sum(), strict=True):
                rel.append(
                    dict(
                        key=key,
                        refresh_h=minutes // 60,
                        period=period,
                        method=method,
                        p=p,
                        empirical=r,
                    )
                )
        x = b.sum(axis=3) if d == 7 else b[:, :, :, d]
        for label, idx in groups.items():
            if label != "all" and d != 7:
                continue
            n = x[0, :, :, 0][:, idx]
            for j, method in enumerate(methods):
                sums = x[j, ..., 1:][:, idx] * WEIGHT
                z = [FIELDS.index(k) for k in CI_FIELDS]
                _, draws = estimates(n, sums[..., z])
                keep = n.sum(0) > 0
                site = sums.sum(0)[keep] / n.sum(0)[keep, None]
                if not j:
                    raw, raw_draws = site, draws
                diff = site - raw
                row = dict(
                    key=key,
                    refresh_h=minutes // 60,
                    period=period,
                    group=label,
                    method=method,
                    sites=len(site),
                    forecasts=int(n.sum()),
                    levels=len(levels),
                    better_sites=int((diff[:, 0] < 0).sum()),
                    mean_abs_coverage80_error=abs(site[:, 4] - 80).mean(),
                )
                row.update(zip(FIELDS, site.mean(0), strict=True))
                for i, k in enumerate(CI_FIELDS):
                    row["delta_" + k] = diff[:, z[i]].mean()
                    bounds(row, k, draws[:, i])
                    bounds(row, "delta_" + k, draws[:, i] - raw_draws[:, i])
                rows.append(row)
                if label == "all":
                    for i, values in zip(np.flatnonzero(keep), site, strict=True):
                        priv.append(
                            dict(
                                key=key,
                                refresh_h=minutes // 60,
                                period=period,
                                method=method,
                                site_j=i,
                                **dict(zip(FIELDS, values, strict=True)),
                            )
                        )
    return rows, rel, priv


def main():
    from estate_patterns import observed

    PUBLIC.mkdir(parents=True, exist_ok=True)
    s = observed().reset_index(drop=True)
    cohort = load("main")
    groups = {"all": np.ones(77, bool)}
    for k, name in enumerate(("acute", "inpatient_other", "clinical_other")):
        groups[name] = cohort["service"] == k
    for name in s.chp.unique():
        groups["CHP_" + name.replace(" ", "_")] = (s.chp == name).to_numpy()
    cache = ROOT / "report_cache"
    cache.mkdir(exist_ok=True, mode=0o700)
    files = ("demand", "reliability", "site_results")
    tables = {k: [] for k in files}
    for path in sorted(ROOT.glob("*_00.npz")):
        key = path.stem[:-3]
        for minutes, offsets in [(1440, [0]), (720, [0, 24]), (360, [0, 12, 24, 36])]:
            sources = [ROOT / f"{key}_{u:02d}.npz" for u in offsets] + [
                SITE / f"{key.removeprefix('emos_')}_{minutes}.npz"
            ]
            if not all(p.is_file() for p in sources):
                continue
            extra = [ROOT / "learned" / f"{key}_{u:02d}.npz" for u in offsets]
            if all(p.is_file() for p in extra):
                sources.extend(extra)
            outputs = [cache / f"{key}_{minutes}_{name}.csv" for name in files]
            newest = max(p.stat().st_mtime for p in sources + [Path(__file__)])
            if not all(p.is_file() and p.stat().st_mtime >= newest for p in outputs):
                groups_for_panel = (
                    groups
                    if key.removeprefix("emos_") not in VISITS
                    else {"all": np.ones(31, bool)}
                )
                data = report(key, groups_for_panel, minutes, offsets)
                for out, rows in zip(outputs, data, strict=True):
                    pd.DataFrame(rows).to_csv(
                        out.with_suffix(".tmp"), index=False, float_format="%.9g"
                    )
                    out.with_suffix(".tmp").replace(out)
                print(key, minutes, "verified", len(data[0]))
            for name, out in zip(files, outputs, strict=True):
                tables[name].append(pd.read_csv(out))
    for name in files:
        dest = (ROOT if name == "site_results" else PUBLIC) / (name + ".csv")
        frame = pd.concat(tables[name], ignore_index=True)
        frame.to_csv(dest.with_suffix(".tmp"), index=False, float_format="%.9g")
        dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    with open(ROOT / "report.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
        from input_calibration_contrasts import main as compare_inputs

        compare_inputs()
