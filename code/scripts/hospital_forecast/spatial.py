"""Direct temporal regressions with geographic pooling or one-hop diffusion of pre-issue loads."""

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from design import DATES, load
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.stats import norm
from sklearn.metrics.pairwise import haversine_distances
from surveillance import covariates
from trees import feature_table
from windows import CAL, save_predictions

from sense_energy.config import DATA_DIR

LEVELS = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])


def geography(out):
    sites = pd.read_csv(out / "roster.csv").site
    geo = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code").loc[sites]
    coords = np.radians(geo[["latitude", "longitude"]].to_numpy())
    return 6371 * haversine_distances(coords), geo


def adjacency(distance, a, study):
    stamps = (
        pd.to_datetime(a["utc"], unit="ns", utc=True)
        .tz_convert("Europe/London")
        .tz_localize(None)
        .normalize()
    )
    train = (stamps >= DATES[study][0]) & (stamps <= DATES[study][1])
    raw = pd.DataFrame(a["y"])
    anomalies = (raw - raw.shift(336)).loc[train]
    similarity = anomalies.corr(min_periods=336).fillna(-1).to_numpy()
    graphs = {}
    for name, metric in [("geo", distance), ("correlation", -similarity)]:
        metric = metric.copy()
        np.fill_diagonal(metric, np.inf)
        w = np.zeros_like(metric)
        peers = np.argsort(metric, axis=1, kind="stable")[:, :4]
        np.put_along_axis(w, peers, 1.0, axis=1)
        graphs[name] = w
    perm = np.random.default_rng(413).permutation(len(distance))
    graphs["shuffled"] = graphs["geo"][np.ix_(perm, perm)]
    return graphs


def graph_features(k, a, w):
    """Four channels summarising normalised donor loads at the last meter interval."""
    h = a["hist"]
    raw = a["y"]
    result = np.empty((len(k), 4), dtype=np.float32)
    for last, indices in k.groupby("last", sort=False).indices.items():
        past = h[last - 335 : last + 1]
        scale = np.maximum(past.mean(axis=0), 0.1)
        prev = h[last - 671 : last - 335]
        channels = np.stack(
            [
                past[-1] / scale,
                past[-12:].mean(axis=0) / scale,
                (past[-48:] - prev[-48:]).mean(axis=0) / scale,
                (past[-12:] - prev[-12:]).mean(axis=0) / scale,
            ],
            axis=1,
        )
        avail = np.isfinite(raw[last - 335 : last + 1]).mean(axis=0) >= 0.8
        avail &= np.isfinite(raw[last - 47 : last + 1]).any(axis=0)
        weights = w * avail
        den = weights.sum(axis=1, keepdims=True)
        agg = (weights @ channels) / np.where(den > 0, den, np.nan)
        result[indices] = agg[k.j.to_numpy()[indices]]
    return pd.DataFrame(
        np.repeat(result, 50, axis=0),
        columns=["peer_last", "peer_6h", "peer_change24", "peer_change6"],
    )


def bayesian(out, k, x, y, scale, train, val, test, dist):
    # The likelihood describes normalized load conditional on past loads and issued weather.
    # A Matérn-3/2 prior links coefficients at nearby hospitals. Its empirical centre and
    # per-site observation variances are estimated on training readings only.
    names = [
        "lag_1d",
        "lag_2d",
        "lag_7d",
        "lag_14d",
        "lag_21d",
        "lag_28d",
        "last_reading",
        "mean_last_6h",
        "mean_last_day",
        *CAL,
        "heating_degree",
        "cooling_degree",
    ]
    X = x[names].to_numpy(dtype=np.float64, copy=True)
    X[:, :9] = np.clip(X[:, :9], 0, 6)
    X[:, -2:] /= 10
    X = np.column_stack(
        [
            np.ones(len(X)),
            X,
            X[:, names.index("clock_sin")] * X[:, names.index("holiday")],
            X[:, names.index("clock_cos")] * X[:, names.index("holiday")],
        ]
    )
    j = np.repeat(k.j.to_numpy(), 50)
    n = len(dist)
    xx = []
    xy = []
    noise = []
    target = y / scale
    for s in range(n):
        mask = train & (j == s)
        z = X[mask]
        v = target[mask]
        xx.append(z.T @ z)
        xy.append(z.T @ v)
        b = np.linalg.solve(xx[-1] + 0.1 * np.eye(X.shape[1]), xy[-1])
        noise.append(max(np.mean((v - z @ b) ** 2), 0.0001))
    noise = np.array(noise)
    p = X.shape[1]
    center = np.linalg.solve(sum(xx) + np.eye(p), sum(xy))
    gram = block_diag(*[g / v for g, v in zip(xx, noise, strict=True)])
    rhs = np.concatenate([(s - g @ center) / v for g, s, v in zip(xx, xy, noise, strict=True)])
    records = []
    for arm, ranges in [("bayes_temporal", [0]), ("bayes_spatial", [25, 100])]:
        best = np.inf
        for radius in ranges:
            u = np.sqrt(3) * dist / max(radius, 1)
            kernel = 0.3 * np.eye(n) + 0.7 * (1 + u) * np.exp(-u) if radius else np.eye(n)
            prec = np.kron(np.linalg.inv(kernel), np.eye(p))
            for prior_sd in [0.03, 0.15]:
                chol = cho_factor(gram + prec / prior_sd**2, check_finite=False)
                beta = center + cho_solve(chol, rhs).reshape(n, p)
                pred = np.einsum("ij,ij->i", X[val], beta[j[val]])
                loss = np.abs(target[val] - pred).mean()
                records.append((arm, radius, prior_sd, loss))
                if loss < best:
                    best = loss
                    chosen = beta, chol
        beta, chol = chosen
        means = np.einsum("ij,ij->i", X[test], beta[j[test]])
        cov = cho_solve(chol, np.eye(n * p))
        var = np.empty(test.sum())
        for s in range(n):
            ix = j[test] == s
            xs = X[test][ix]
            ss = cov[s * p : (s + 1) * p, s * p : (s + 1) * p]
            var[ix] = noise[s] + np.einsum("ij,ij->i", xs @ ss, xs)
        q = (means[:, None] + np.sqrt(var[:, None]) * norm.ppf(LEVELS)) * scale[test, None]
        save_predictions(out, arm, (means * scale[test]).reshape(-1, 50))
        (out / "distributions").mkdir(exist_ok=True)
        save_predictions(out / "distributions", arm, q.reshape(-1, 50, len(LEVELS)))
        print(out.name, arm, best, flush=True)
    pd.DataFrame(
        records, columns=["model", "range_km", "prior_sd", "validation_mae_weekly_units"]
    ).to_csv(out / "bayesian_validation.csv", index=False)


def run(study, mode):
    out, k, a = load(study)
    dist, geo = geography(out)
    x, base, scale, y, valid = feature_table(k, a)
    labels = np.repeat(k.split.to_numpy(), 50)
    ok = valid & np.isfinite(y)
    train = (labels == "train") & ok
    val = (labels == "validation") & ok
    test = labels == "test"
    if mode == "bayes":
        bayesian(out, k, x, y, scale, train, val, test, dist)
        return
    cols = base + CAL + ["temperature", "heating_degree", "cooling_degree", "temperature_mean"]
    day = k.day.dt.dayofyear.to_numpy()
    for name, vals in [
        ("annual_sin", np.sin(2 * np.pi * day / 365.25)),
        ("annual_cos", np.cos(2 * np.pi * day / 365.25)),
    ]:
        x[name] = np.repeat(vals, 50)
        cols.append(name)
    if mode == "graph":
        graphs = adjacency(dist, a, study)
        own = graph_features(k, a, np.eye(len(dist))).add_prefix("self_")
        x = pd.concat([x, own], axis=1)
        cols += list(own)
        arms = {"diffusion_self": cols.copy()}
        for name, w in graphs.items():
            features = graph_features(k, a, w).add_prefix(name + "_")
            x = pd.concat([x, features], axis=1)
            arms["diffusion_" + name] = cols + list(features)
    else:
        seasonal = pd.get_dummies(k.site.map(geo.region_ons), prefix="area", dummy_na=True)
        s = pd.DataFrame(
            np.repeat(seasonal.to_numpy(dtype=np.float32), 50, axis=0), columns=seasonal.columns
        )
        virus = covariates(k)
        coverage = k[["split", "scheduled", "day", "site", "issue"]].join(virus)
        coverage.to_parquet(out / "surveillance_issues.parquet", index=False)
        features = pd.DataFrame(np.repeat(virus.to_numpy(), 50, axis=0), columns=virus.columns)
        cols += list(s)
        x = pd.concat([x, s, features], axis=1)
        nat = [
            c
            for c in virus
            if c.startswith("national") and virus.loc[k.split.eq("train"), c].notna().any()
        ]
        reg = [
            c
            for c in virus
            if c.startswith("regional") and virus.loc[k.split.eq("train"), c].notna().any()
        ]
        published = features[nat + reg].notna().astype("float32").add_suffix("_available")
        x = pd.concat([x, published], axis=1)
        matched = cols + list(published)
        arms = {
            "resp_calendar_weather": cols,
            "resp_availability": matched,
            "resp_national": matched + nat,
            "resp_regional": matched + nat + reg,
        }
        if mode == "wave":
            change = [
                c
                for c in virus
                if c.startswith("change_") and virus.loc[k.split.eq("train"), c].notna().any()
            ]
            arms = {"resp_wave": matched + nat + reg + change}
    logs = []
    for name, cc in arms.items():
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=900,
            num_leaves=31,
            min_child_samples=80,
            learning_rate=0.045,
            random_state=413,
            n_jobs=6,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(
            x.loc[train, cc],
            y[train] / scale[train],
            eval_set=[(x.loc[val, cc], y[val] / scale[val])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(32, verbose=False)],
        )
        pred = model.predict(x.loc[test, cc]) * scale[test]
        save_predictions(out, name, pred.reshape(-1, 50))
        logs.append(
            dict(
                model=name,
                iterations=model.best_iteration_,
                validation_mae_weekly_units=model.best_score_["valid_0"]["l1"],
                features=",".join(cc),
            )
        )
        print(study, name, logs[-1]["iterations"], flush=True)
    pd.DataFrame(logs).to_csv(out / (mode + "_validation.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["graph", "bayes", "resp", "wave"])
    parser.add_argument("studies", nargs="*", default=["main", "mobility"])
    args = parser.parse_args()
    for study in args.studies:
        run(study, args.mode)
