"""Shared hospital rolling-origin design. A row is labelled by its interval START."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "code" / s)
    for s in ("scripts/hospital_profiles", "scripts/hospital_forecast_v2", "src")
]
from cohort import DATA, OUT, PANEL  # noqa: E402
from foundation import native_levels  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.resolve()))

DEST = OUT / "rolling"
PRIV = DEST / "private"
LOG = PRIV / "logs"
for path in [DEST, PRIV, LOG]:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
P = np.array(native_levels("large"))
SCHEDULE = np.array([1, 2, 6, 12, 24, 48])
H = 384
HALF = 1800000000000
END = int(pd.Timestamp("2026-12-22 10:53", tz="UTC").timestamp())


def save(path, **kw):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez(tmp, **kw)
    tmp.replace(path)


def load(name):
    with np.load(PRIV / (name + ".npz")) as f:
        return dict(f)


def make(visits=False):
    import build_panel
    from build_panel import causal_fill
    from site_clusters import load_clusters

    with np.load(PANEL / "panel.npz") as f:
        a = dict(f)
    days = pd.to_datetime(a["day"][::48])

    def idx(x):
        return int(days.get_loc(x)) * 48

    if visits:
        sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/analysis"))
        import visit_transfer as vt

        path = PANEL.parent / "hospital_forecast/mobility"
        r = pd.read_csv(path / "roster.csv")
        with np.load(path / "panel.npz") as f:
            np.testing.assert_array_equal(f["utc"], a["wall"])
            ix = vt.duplicate_index(r)
            for k in ["y", "hist"]:
                a[k] = f[k]
                a[k][:, ix] /= 2
        v, _, _, crosswalk = vt.source()
        v = v[crosswalk.loc[r.site].to_numpy()]
        a["visits"] = np.log1p(v.reindex(days).to_numpy("f"))
        assert a["visits"][days.get_loc("2024-06-01")].shape == (31,)
        print("Footfall days", np.isfinite(a["visits"]).any(1).sum())
        r["trust"] = r.organisation_name.str.strip()
        r["acute"] = False
        r["region"] = "all"
        dates = ["2024-04-01", "2024-09-30", "2024-10-01", "2024-10-31", "2024-11-01", "2025-01-01"]
        r["cluster"] = 0
    else:
        r = pd.read_csv(PANEL / "roster.csv").sort_values("j")
        r["cluster"] = load_clusters().set_index("j").loc[r.j, "cluster"].to_numpy()
        # Half-open splits. The final day of January and March are buffers.
        dates = ["2023-06-01", "2025-01-31", "2025-02-01", "2025-03-31", "2025-04-01", None]
        previous = build_panel.PRETEST_END
        try:
            build_panel.PRETEST_END = "2025-01-30"
            wall, ids, clean = build_panel.main(return_clean_meters=True)
        finally:
            build_panel.PRETEST_END = previous
        assert wall.equals(pd.to_datetime(a["wall"]))
        use = np.isin(ids, r.site)
        z = clean[:, use]
        to_site = (ids[use][None, :] == r.site.to_numpy()[:, None]).astype("f")
        np.testing.assert_array_equal(to_site.sum(1), r.meters)
        assert (to_site.sum(0) == 1).all()
        y = np.nan_to_num(z) @ to_site.T
        y[(~np.isfinite(z)).astype("f") @ to_site.T > 0] = np.nan
        y[y < 0] = np.nan
        a["y"] = y.astype("f")
        a["hist"] = causal_fill(a["y"])
    for k in ["y0", "hist0"]:
        a.pop(k, None)
    a["split"] = np.array([idx(d) if d else len(a["y"]) for d in dates])
    tr, te, val, ve, ts, stop = a["split"]
    scale = np.nanmean(a["y"][tr:te].astype(float), axis=0)
    if not visits:
        assert np.isfinite(scale).all() and (scale > 0).all()
        assert (np.isfinite(a["y"][tr:te]).mean(axis=0) >= 0.85).all()
        assert (stop - ts) // 48 >= 365
    a["scale"] = scale
    a["service"] = np.select([r.acute, r.inpatient], [0, 1], 2)
    for k in ["region", "trust", "cluster"]:
        a[k] = pd.factorize(r[k], sort=True)[0]
        assert a[k].min() >= 0
    g = (
        pd.read_parquet(DATA / "geo/sites_geo.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        .loc[r.site]
    )
    a["coords"] = g[["latitude", "longitude"]].to_numpy(float)
    assert np.isfinite(a["coords"]).all()
    a["chp"] = r.chp.to_numpy(int) if not visits else np.zeros(len(r), int)
    a["area"] = pd.to_numeric(g.site_gross_internal_area, errors="coerce").to_numpy(float)
    count = np.vstack(
        [np.zeros((1, len(r)), np.int32), np.isfinite(a["y"]).cumsum(0, dtype=np.int32)]
    )
    eligible = np.zeros_like(a["y"], bool)
    eligible[336:] = (count[336:-1] - count[:-337] >= 269) & (count[336:-1] - count[288:-49] > 0)
    a["ok"] = eligible
    clock = pd.to_datetime(a["wall"])
    a["clock"] = np.cumsum(a["clock_change"], dtype=np.int32)
    a["year"] = clock.dayofyear.to_numpy(np.int16)
    a["month"] = clock.month.to_numpy(np.int8)
    # Whole 16:30-to-16:00 decision baskets, never use a future interval as a reading.
    anchors = np.arange(ts - 15, stop - 47, 48)
    anchors = anchors[a["clock"][anchors + 47] == a["clock"][anchors - 1]]
    a["anchors"] = anchors
    c = 0
    for b in anchors:
        end = min(b + H, stop)
        i = np.arange(b, end)
        good = a["clock"][i] == a["clock"][b - 1]
        assert ((a["utc"][i[good]] - a["utc"][b]) == (i[good] - b) * HALF).all()
        c += (~good).sum()
    print(len(r), "sites", len(anchors), "decision baskets", c, "clock exclusions", flush=True)
    if not visits:
        G = [to_site]
        names = ["site"] * len(r)
        for label in ["trust", "region", "cluster", "service"]:
            m = np.eye(1 + max(a[label]))[a[label]].T @ to_site
            G.append(m)
            assert np.all(m.sum(axis=0) == 1)
            names.extend([label] * len(m))
        G.append(np.ones((1, z.shape[1])))
        names.append("sample")
        s = np.vstack([np.eye(z.shape[1]), *G]).astype("f")
        y = np.nan_to_num(z) @ s.T
        y[(~np.isfinite(z)).astype("f") @ s.T > 0] = np.nan
        y[y < 0] = np.nan
        np.testing.assert_allclose(
            y[:, len(z.T) : len(z.T) + len(r)].astype("f"), a["y"], equal_nan=True
        )
        print(
            "Grouped nodes",
            pd.Series(["meter"] * z.shape[1] + names).value_counts().to_dict(),
            "complete test half-hours",
            np.isfinite(y[ts:, -1]).sum(),
            flush=True,
        )
        save(
            PRIV / "nodes.npz",
            y=y.astype("f"),
            hist=causal_fill(y),
            s=s,
            labels=np.array(["meter"] * z.shape[1] + names),
        )
    save(PRIV / ("visit.npz" if visits else "main.npz"), **a)


if __name__ == "__main__":
    make()
    make(True)
