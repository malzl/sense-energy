"""Descriptive error distributions by hospital, training load-shape cluster and coincident totals."""

import numpy as np
import pandas as pd
from design import DATES, load
from sklearn.cluster import KMeans


def summarize(study, out, f, models):
    _, _, a = load(study)
    raw = a["y"]
    site_names = pd.read_csv(out / "roster.csv").site
    local = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert("Europe/London")
    day = local.tz_localize(None).normalize()
    trained = (day >= DATES[study][0]) & (day <= DATES[study][1])
    halfhour = local.hour * 2 + local.minute // 30
    group = (local.dayofweek >= 5) * 48 + halfhour
    shapes = pd.DataFrame(raw[trained], columns=site_names).groupby(group[trained]).mean().T
    shapes = shapes.div(shapes.mean(axis=1), axis=0)
    km = KMeans(n_clusters=4, n_init=32, random_state=413).fit(shapes)
    weekend_ratio = km.cluster_centers_[:, 48:].mean(1) / km.cluster_centers_[:, :48].mean(1)
    order = np.argsort(np.argsort(weekend_ratio)) + 1
    clusters = pd.Series(order[km.labels_], index=shapes.index)
    profile = shapes.assign(cluster=clusters).groupby("cluster").mean()
    profile.columns = [
        ("weekend" if i >= 48 else "weekday") + f"_{i % 48:02}" for i in profile.columns
    ]
    profile.to_csv(out / "load_cluster_profiles.csv")
    f = f.loc[f.scheduled, ["site", "trust", "target_utc", "day", "actual", *models]].copy()
    f["cluster"] = f.site.map(clusters)
    rows = []
    for level in ["site", "cluster", "trust", "observed panel"]:
        if level == "observed panel":
            f[level] = "All reporting sites"
        for label, g in f.groupby(level, sort=True):
            if level == "site":
                sums = g
                counts = np.ones(len(g))
            else:
                agg = g.groupby("target_utc")
                sums = agg[["actual", *models]].sum()
                counts = agg.site.size().to_numpy()
            y = sums.actual.to_numpy(float)
            e = sums[models].to_numpy(dtype=float) - y[:, None]
            quantiles = np.quantile(e, [0.05, 0.5, 0.95], axis=0)
            nmae = 100 * np.abs(e).sum(axis=0) / y.sum()
            for col, m in enumerate(models):
                rows.append(
                    dict(
                        level=level,
                        group=str(label),
                        model=m,
                        sites=g.site.nunique(),
                        dates=g.day.nunique(),
                        intervals=len(y),
                        sites_per_interval_min=counts.min(),
                        sites_per_interval_median=np.median(counts),
                        sites_per_interval_max=counts.max(),
                        nmae=nmae[col],
                        bias_pct=100 * e[:, col].sum() / y.sum(),
                        p05_kwh=quantiles[0, col],
                        median_kwh=quantiles[1, col],
                        p95_kwh=quantiles[2, col],
                        under_pct=100 * np.mean(e[:, col] < 0),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "hierarchy_errors.csv", index=False)
