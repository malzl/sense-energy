"""Expanded SENSE mobility archive, geospatial crosswalk and matched forward ridge comparisons."""

import hashlib
import json
from zipfile import ZipFile

import geopandas as gp
import numpy as np
import pandas as pd
from mobility_overlap_footfall import visit_lags
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from sense_energy.analysis import forecast_anatomy as anatomy
from sense_energy.config import DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION
from sense_energy.experiments.features import _holiday_set

OUT = REPORTS_DIR / "updated_mobility"
ZIP = PROJECT_ROOT / "updated_mobility.zip"
DATES = pd.date_range("2024-01-01", "2024-12-31")


def table(z, suffix, **kwargs):
    [member] = [x for x in z.namelist() if x.endswith("." + suffix + ".csv")]
    return pd.read_csv(z.open(member), **kwargs)


def source():
    with ZipFile(ZIP) as z:
        counts = table(
            z,
            "ec_nhs_visitation_2024",
            header=None,
            names=["fid", "day", "visits"],
            parse_dates=["day"],
        )
        assert not counts.duplicated(["fid", "day"]).any() and counts.visits.min() > 0
        v = counts.pivot(index="day", columns="fid", values="visits").reindex(DATES)
        mvp = (
            table(z, "ec_mvp_campus_visitation_2024", parse_dates=["date"])
            .pivot(index="date", columns="id", values="visits")
            .reindex(DATES)
        )
        ids = table(z, "ec_nhs_ids")
        assert ids.fid.is_unique and ids.merged_poly_id.is_unique
        polys = gp.read_file("zip://" + str(ZIP) + "!nhs_polygons_2026_04_04.gpkg").merge(
            ids, left_on="MERGED_POLY_ID", right_on="merged_poly_id", validate="1:1"
        )
        assert set(polys.fid) == set(v.columns)
        sites = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").dropna(
            subset=["latitude", "longitude"]
        )
        points = gp.GeoDataFrame(
            sites, geometry=gp.points_from_xy(sites.longitude, sites.latitude), crs=4326
        )
        joined = gp.sjoin(points, polys, predicate="within")[["site_code", "fid"]]
        matched = (
            joined.loc[~joined.site_code.duplicated(False) & ~joined.fid.duplicated(False)]
            .set_index("site_code")
            .fid
        )
    return v, mvp, joined, matched


def calendar():
    d = DATES
    x = pd.get_dummies(d.dayofweek, dtype=float).set_axis(d)
    x.columns = [f"dow_{i}" for i in x]
    x["sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
    x["cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)
    x["holiday"] = d.isin(pd.DatetimeIndex(sorted(_holiday_set([2024]))))
    x["christmas"] = (d.month == 12) & (d.day >= 24)
    return x.astype(float)


def evaluate(preds, name, *, input_errors=False):
    df = pd.concat(preds, ignore_index=True)
    outputs = []
    monthly = []
    cohort_hashes = {}
    for target, group in df.groupby("target"):
        keys = group[["day", "id"]].copy()
        keys["day"] = pd.to_datetime(keys.day).dt.strftime("%Y-%m-%d")
        keys["id"] = keys.id.astype(str)
        cohort_hashes[target] = hashlib.sha256(
            keys.sort_values(["day", "id"]).to_csv(index=False).encode()
        ).hexdigest()
        y = group.pivot(index="day", columns="id", values="actual")
        rng = np.random.default_rng(20261126)
        n = len(y)
        draws = (rng.integers(n, size=(2000, (n + 13) // 14))[:, :, None] + np.arange(14)).reshape(
            2000, -1
        )[:, :n] % n
        methods = [c for c in group if c.startswith("m_") and group[c].notna().any()]
        err = {}
        for m in methods:
            p = group.pivot(index="day", columns="id", values=m)
            assert p.isna().equals(y.isna())
            err[m] = p if input_errors else (p - y).abs()
        weights = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
        denom = y.sum().to_numpy()
        base = err["m_base"]
        for m in methods:
            delta = (err[m] - base).fillna(0).to_numpy()
            obs = y.fillna(0).to_numpy()
            num = weights @ delta
            den = weights @ obs
            bs = 100 * np.nanmean(
                np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0), axis=1
            )
            for month in sorted(y.index.month.unique()):
                mask = y.index.month == month
                for scope, selected in [("month", mask), ("omit_month", ~mask)]:
                    num_month = delta[selected].sum(0)
                    den_month = obs[selected].sum(0)
                    use = den_month > 0
                    monthly.append(
                        dict(
                            target=target,
                            method=m,
                            scope=scope,
                            month=month,
                            sites=int(use.sum()),
                            site_days=int(y.iloc[selected].count().sum()),
                            delta_pp=100 * (num_month[use] / den_month[use]).mean(),
                        )
                    )
            dif = 100 * delta.sum(0) / denom
            pooled_bs = 100 * num.sum(axis=1) / den.sum(axis=1)
            outputs.append(
                dict(
                    target=target,
                    method=m,
                    sites=len(denom),
                    days=len(y),
                    site_days=len(group),
                    nmae=100 * (err[m].sum().to_numpy() / denom).mean(),
                    pooled_nmae=100 * err[m].sum().sum() / denom.sum(),
                    pooled_delta_pp=100 * delta.sum() / denom.sum(),
                    pooled_lo=np.quantile(pooled_bs, 0.025),
                    pooled_hi=np.quantile(pooled_bs, 0.975),
                    delta_pp=dif.mean(),
                    lo=np.quantile(bs, 0.025),
                    hi=np.quantile(bs, 0.975),
                    improved=int((dif < 0).sum()),
                )
            )
    (OUT / f"{name}_cohort.json").write_text(json.dumps(cohort_hashes, indent=2))
    pd.DataFrame(monthly).to_csv(OUT / f"{name}_monthly.csv", index=False)
    pd.DataFrame(outputs).to_csv(OUT / f"{name}_scores.csv", index=False)


def ridge(y, features, site, target):
    rows = []
    for start in pd.date_range("2024-05-01", "2024-12-01", freq="MS"):
        ok = y.notna() & np.isfinite(pd.concat(features.values(), axis=1)).all(axis=1)
        train = ok & (start - pd.Timedelta(days=2) >= DATES)
        test = ok & (start <= DATES) & (start + pd.offsets.MonthBegin() > DATES)
        if train.sum() < 35 or not test.any():
            continue
        a = pd.DataFrame(dict(actual=y[test], id=site, target=target))
        for k, x in features.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            model.fit(x[train], y[train])
            a["m_" + k] = model.predict(x[test]).clip(0)
        rows.append(a.rename_axis("day").reset_index())
    return rows


def main():
    v, mvp, joined, matched = source()
    OUT.mkdir(exist_ok=True)
    with ZipFile(ZIP) as z:
        inventory = {}
        for n in z.namelist():
            if n.endswith(".csv"):
                k = n.split(".")[-2]
                f = table(z, k, header=None) if k == "ec_nhs_visitation_2024" else table(z, k)
                inventory[k] = len(f)
        profiles = []
        for sector in ["nhs", "unis"]:
            for typ in ["income", "agebands", "styles"] + (
                ["travel_distance"] if sector == "nhs" else []
            ):
                t = table(z, f"ec_{sector}_{typ}").set_index("fid")
                for col, val in t.mean().items():
                    profiles.append(
                        dict(sector=sector, profile=typ, category=col, mean_pct=val, n=len(t))
                    )
        pd.DataFrame(profiles).to_csv(OUT / "profile_summary.csv", index=False)
    stats = dict(
        sha256=hashlib.sha256(ZIP.read_bytes()).hexdigest(),
        rows=int(v.count().sum()),
        fids=v.shape[1],
        complete=int(v.notna().all().sum()),
        missing=int(v.isna().sum().sum()),
        polygon_hits=len(joined),
        unique_sites=len(matched),
        inventory=inventory,
        attribution=ATTRIBUTION,
    )
    (OUT / "inventory.json").write_text(json.dumps(stats, indent=2))
    df = anatomy.wc.panel()
    df = df[(df.date.dt.year == 2024) & df.site_code.isin(matched.index)].copy()
    wide = v[matched.to_numpy()].set_axis(matched.index, axis=1)
    df = df.merge(
        wide.rename_axis("date").stack().rename("visits").reset_index(), on=["date", "site_code"]
    )
    df["uni_visits"] = df.date.map(mvp.university)
    df["log_visits"] = np.log(df.visits)
    df["log_uni"] = np.log(df.uni_visits)
    df["month"] = df.date.dt.month
    df["dow"] = df.date.dt.dayofweek
    df = df.groupby("site_code").filter(lambda f: len(f) >= 120).sort_values(["site_code", "date"])
    reg = anatomy.mobility_regression(df)
    reg["p_fdr"] = reg.groupby(["model", "term"]).p.transform(
        lambda p: multipletests(p, method="fdr_bh")[1]
    )
    reg.to_csv(OUT / "elasticities.csv", index=False)
    old = anatomy.mobility_regression()
    old.to_csv(OUT / "legacy_elasticities.csv", index=False)
    cal = calendar()
    preds = []
    # Scale donors using January only; forecast evaluation begins in May.
    scales = v.loc[:"2024-01-31"].mean().replace(0, np.nan)
    rel = v / scales
    tot = rel.sum(axis=1)
    num = rel.count(axis=1)
    for site in v:
        y = v[site]
        peers = (tot - rel[site].fillna(0)) / (num - rel[site].notna().astype(int))
        x = cal.join(visit_lags(y))
        peer = visit_lags(peers).add_prefix("peers_")
        preds.extend(
            ridge(
                y,
                {
                    "base": x,
                    "peer_lags": x.join(peer),
                    "peer_today": x.assign(contemporaneous=peers),
                },
                site,
                "visits",
            )
        )
    predicted = pd.concat(preds, ignore_index=True)
    losses = predicted[["id", "day"]].copy()
    for arm in ("m_base", "m_peer_lags", "m_peer_today"):
        losses[arm] = (predicted[arm] - predicted["actual"]).abs()
    losses.to_parquet(OUT / "national_ridge_absolute_errors.parquet", index=False)
    evaluate(preds, "national_visits")
    preds = []
    for site, part in df.groupby("site_code"):
        part = part.set_index("date").reindex(DATES)
        vis = wide[site]
        for target in ["kw", "peak_kw"]:
            y = part[target]
            x = cal.join(visit_lags(y))
            fs = {
                "base": x,
                "visit_lags": x.join(visit_lags(vis).add_prefix("vis_")),
                "visit_today": x.assign(vis=vis),
                "university_today": x.assign(uni=mvp.university),
            }
            preds.extend(ridge(y, fs, site, target))
    evaluate(preds, "electricity")
    print(stats, flush=True)


if __name__ == "__main__":
    main()
