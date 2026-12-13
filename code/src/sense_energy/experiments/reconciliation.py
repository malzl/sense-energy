"""Hierarchical reconciliation of the PoC point forecasts.

The demand hierarchy is exact in the data: a site is the sum of its active
meters, a trust the sum of its sites, a region the sum of its trusts and the
national total the sum of the regions (over the 91 PoC sites). Every node has a
*base* forecast from the per-level runs; a reconciliation maps the base
forecasts of all nodes to a coherent set through ``S @ G`` (Hyndman et al.):

* ``base``        - the direct forecasts as they are (not coherent)
* ``bottom_up``   - sum the meters upwards
* ``top_down``    - split the national forecast by the meters' shares over the
                    last 28 days before the origin
* ``middle_out``  - trust forecasts split to meters by recent shares, summed above
* ``ols``         - least-squares projection (Hyndman et al. 2011)
* ``wls_struct``  - weights = number of meters under each node
* ``wls_var``     - weights = variance of each node's past base errors
* ``mint_shrink`` - full shrinkage covariance of past base errors (Wickramasuriya
                    et al. 2019, Schaefer-Strimmer shrinkage)

Past errors are those of earlier origins only (expanding window), so the
variance-based methods use nothing from the target day or later; every method
is scored on the same origins after a warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from .hierarchy import LEVELS, group_of
from .poc import load_panel, outputs_dir

logger = get_logger(__name__)

METHODS = [
    "base",
    "bottom_up",
    "top_down",
    "middle_out",
    "ols",
    "wls_struct",
    "wls_var",
    "mint_shrink",
]


@dataclass
class Hierarchy:
    nodes: list[str]  # top to bottom
    level_of: dict[str, str]
    bottom: list[str]
    S: np.ndarray  # n x m summing matrix
    y: pd.DataFrame  # observed values, T x n (NaN where not strictly observed)
    y_imp: pd.DataFrame  # short-gap-imputed values, T x n
    parent_trust: dict[str, str]  # bottom node -> trust node


def build_hierarchy(config: dict[str, Any]) -> Hierarchy:
    panels = {lvl: load_panel({**config, "level": lvl}) for lvl in LEVELS}
    site = panels["site"]
    meter = panels["meter"]
    site_of = {m: next(iter(d)) for m, d in meter.members.items()}
    bottom = [m for m in meter.sites if site_of[m] in set(site.sites)]
    trust_of = group_of(site.site_meta, "trust").to_dict()
    region_of = group_of(site.site_meta, "region").to_dict()
    nodes = (
        panels["total"].sites + panels["region"].sites + panels["trust"].sites + site.sites + bottom
    )
    level_of = {n: lvl for lvl in LEVELS for n in panels[lvl].sites}
    ancestors = {}
    for m in bottom:
        s = site_of[m]
        ancestors[m] = {m, s, trust_of[s], region_of[s], "national"}
    S = np.zeros((len(nodes), len(bottom)))
    for j, m in enumerate(bottom):
        for i, n in enumerate(nodes):
            if n in ancestors[m]:
                S[i, j] = 1.0
    y = pd.concat([panels[lvl].y_raw[panels[lvl].sites] for lvl in LEVELS], axis=1)[nodes]
    y_imp = pd.concat([panels[lvl].y_imp[panels[lvl].sites] for lvl in LEVELS], axis=1)[nodes]
    y = y.loc[:, ~y.columns.duplicated()]
    y_imp = y_imp.loc[:, ~y_imp.columns.duplicated()]
    parent_trust = {m: trust_of[site_of[m]] for m in bottom}
    logger.info(
        "hierarchy: %d nodes (%s), %d bottom meters",
        len(nodes),
        {lvl: len(panels[lvl].sites) for lvl in LEVELS},
        len(bottom),
    )
    return Hierarchy(nodes, level_of, bottom, S, y[nodes], y_imp[nodes], parent_trust)


def base_forecasts(config: dict[str, Any], model: str, h: Hierarchy) -> pd.DataFrame:
    """Base point forecasts of ``model`` at every node: rows (origin, target), columns nodes."""
    frames = []
    for lvl in LEVELS:
        p = outputs_dir(config, lvl) / (
            "forecasts_baselines.parquet"
            if model in ("seasonal_naive", "profile_quantiles")
            else f"forecasts_{model}.parquet"
        )
        if not p.exists():
            raise FileNotFoundError(f"{model} has no {lvl}-level forecasts ({p})")
        f = pd.read_parquet(p, columns=["model", "site_code", "origin", "target", "point"])
        frames.append(f[f["model"] == model])
    f = pd.concat(frames, ignore_index=True)
    f["origin"] = pd.to_datetime(f["origin"], utc=True)
    f["target"] = pd.to_datetime(f["target"], utc=True)
    wide = f.pivot_table(index=["origin", "target"], columns="site_code", values="point")
    missing = [n for n in h.nodes if n not in wide.columns]
    if missing:
        raise KeyError(f"{model}: no base forecasts for nodes {missing[:5]}...")
    return wide[h.nodes].astype("float64")


def _shrink_cov(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Schaefer-Strimmer shrinkage of the sample covariance toward its diagonal.
    Supports partially observed residual matrices ``R`` (NaN where a node was missing)
    via pairwise available-case covariance projected onto the PSD cone."""
    if np.isfinite(R).all():
        n, p = R.shape
        Rc = R - R.mean(axis=0)
        cov = Rc.T @ Rc / n
        sd = np.sqrt(np.diag(cov))
        sd = np.where(sd > 0, sd, 1.0)
        X = Rc / sd
        corr = X.T @ X / n
        X2 = X**2
        var_corr = (X2.T @ X2) / n**2 - corr**2 / n
        off = ~np.eye(p, dtype=bool)
        lam = (
            float(np.clip(var_corr[off].sum() / (corr[off] ** 2).sum(), 0.0, 1.0))
            if off.any()
            else 0.0
        )
        return lam * np.diag(np.diag(cov)) + (1 - lam) * cov, lam

    # Pairwise available-case covariance when some nodes have gaps
    _, p = R.shape
    fin = np.isfinite(R)
    cnt_1 = np.maximum(fin.sum(axis=0), 1)
    means = np.where(fin, R, 0.0).sum(axis=0) / cnt_1
    Rc = np.where(fin, R - means[None, :], 0.0)
    n_pair = fin.astype(np.float64).T @ fin.astype(np.float64)
    cov = (Rc.T @ Rc) / np.maximum(n_pair, 1.0)
    diag = np.maximum(np.diag(cov), 1e-8)
    np.fill_diagonal(cov, diag)
    sd = np.sqrt(diag)
    X = np.where(fin, Rc / sd[None, :], 0.0)
    corr = np.clip((X.T @ X) / np.maximum(n_pair, 1.0), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    X2 = X**2
    n_eff = np.maximum(n_pair, 2.0)
    var_corr = (X2.T @ X2) / (n_eff**2) - (corr**2) / n_eff
    off = (~np.eye(p, dtype=bool)) & (n_pair >= 10)
    denom = float((corr[off] ** 2).sum()) if off.any() else 0.0
    lam = float(np.clip(var_corr[off].sum() / denom, 0.0, 1.0)) if denom > 0 else 1.0
    shrunk = lam * np.diag(diag) + (1 - lam) * cov
    vals, vecs = np.linalg.eigh(0.5 * (shrunk + shrunk.T))
    psd = (vecs * np.maximum(vals, 1e-8 * float(np.mean(diag)))) @ vecs.T
    return 0.5 * (psd + psd.T), lam


def projection(S: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
    """G such that reconciled = S @ G @ base; W = None gives OLS."""
    n, m = S.shape
    if W is None:
        G = np.linalg.solve(S.T @ S, S.T)
    else:
        Winv_S = np.linalg.solve(W, S)  # W^-1 S
        G = np.linalg.solve(S.T @ Winv_S, Winv_S.T)
    return G


def recent_shares(h: Hierarchy, origin_pos: int, days: int = 28) -> np.ndarray:
    """Each bottom meter's share of the national total over the last ``days`` before the origin."""
    lo = max(0, origin_pos - 48 * days + 1)
    block = h.y_imp[h.bottom].iloc[lo : origin_pos + 1]
    mean = block.mean().to_numpy(dtype="float64")
    mean = np.where(np.isfinite(mean) & (mean > 0), mean, 0.0)
    return mean / mean.sum() if mean.sum() > 0 else np.full(len(h.bottom), 1 / len(h.bottom))


def _reconcile_matrix(
    method: str,
    h: Hierarchy,
    shares: np.ndarray,
    past_errors: np.ndarray | None,
) -> np.ndarray | None:
    """Return the n x n linear reconciliation operator P = S @ G (such that reconciled = Yhat @ P.T),
    or None when historical error estimation cannot yet run."""
    n, m = h.S.shape
    if method == "base":
        return np.eye(n, dtype="float64")
    if method == "bottom_up":
        bottom_idx = [h.nodes.index(b) for b in h.bottom]
        P = np.zeros((n, n), dtype="float64")
        P[:, bottom_idx] = h.S
        return P
    if method == "top_down":
        P = np.zeros((n, n), dtype="float64")
        P[:, h.nodes.index("national")] = h.S @ shares
        return P
    if method == "middle_out":
        G = np.zeros((m, n), dtype="float64")
        trusts = sorted(set(h.parent_trust.values()))
        for t in trusts:
            js = [j for j, mtr in enumerate(h.bottom) if h.parent_trust[mtr] == t]
            w = shares[js]
            w = w / w.sum() if w.sum() > 0 else np.full(len(js), 1 / len(js))
            G[js, h.nodes.index(t)] = w
        return h.S @ G
    if method == "ols":
        G = projection(h.S)
    elif method == "wls_struct":
        G = projection(h.S, np.diag(h.S.sum(axis=1)))
    elif method in ("wls_var", "mint_shrink"):
        if past_errors is None:
            return None
        n_obs_per_node = np.isfinite(past_errors).sum(axis=0)
        if len(past_errors) < 2 * n or (n_obs_per_node < 10).all():
            return None
        if method == "wls_var":
            with np.errstate(all="ignore"):
                var = np.nanvar(past_errors, axis=0)
            pos = np.isfinite(var) & (var > 0)
            floor = float(var[pos].min()) if pos.any() else 1.0
            W = np.diag(np.where(pos, var, floor))
        else:
            W, _ = _shrink_cov(past_errors)
            W = W + 1e-8 * np.trace(W) / n * np.eye(n)
        G = projection(h.S, W)
    else:
        raise KeyError(method)
    return h.S @ G


def reconcile_origin(
    method: str,
    Yhat: np.ndarray,  # rows x n base forecasts of one origin
    h: Hierarchy,
    shares: np.ndarray,
    past_errors: np.ndarray | None,  # rows x n errors of earlier origins (complete rows)
) -> np.ndarray:
    if method == "base":
        return Yhat
    P = _reconcile_matrix(method, h, shares, past_errors)
    if P is None:
        return np.full_like(Yhat, np.nan)
    return Yhat @ P.T


def run(
    config: dict[str, Any], models: list[str], methods: list[str] | None = None
) -> pd.DataFrame:
    """Reconcile and score every model. BLAS is capped at a few threads: the matrices
    are small and forty spinning threads on a busy machine are pathologically slow."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(int(config.get("reconciliation", {}).get("blas_threads", 4))):
        return _run(config, models, methods)


def _run(
    config: dict[str, Any], models: list[str], methods: list[str] | None = None
) -> pd.DataFrame:
    methods = methods or METHODS
    spec = config.get("reconciliation", {})
    warmup = int(spec.get("warmup_origins", 8))
    share_days = int(spec.get("share_days", 28))
    h = build_hierarchy(config)
    n = len(h.nodes)
    rows = []
    for model in models:
        Yhat = base_forecasts(config, model, h)
        origins = sorted(Yhat.index.get_level_values("origin").unique())
        targets_all = Yhat.index.get_level_values("target")
        Y = h.y.reindex(targets_all).to_numpy(dtype="float64")  # rows x n
        errors_hist: list[np.ndarray] = []
        results = {mth: [] for mth in methods}
        scored = np.zeros(len(Yhat), dtype=bool)
        for k, o in enumerate(origins):
            mask = Yhat.index.get_level_values("origin") == o
            yh = Yhat.to_numpy(dtype="float64")[mask]
            y = Y[mask]
            opos = int(h.y.index.searchsorted(o, side="right") - 1)
            shares = recent_shares(h, opos, share_days)
            past = np.concatenate(errors_hist) if errors_hist else None
            if k >= warmup:
                scored |= mask
                for mth in methods:
                    results[mth].append(reconcile_origin(mth, yh, h, shares, past))
            # Retain all rows with observed residuals (pairwise covariance handles partial meter gaps)
            err = yh - y
            has_any = np.isfinite(err).any(axis=1)
            if has_any.any():
                errors_hist.append(err[has_any])
        y_s = Y[scored]
        y_mean = np.nanmean(y_s, axis=0)
        for mth in methods:
            R = np.concatenate(results[mth])
            ae = np.abs(R - y_s)
            mae = np.nanmean(ae, axis=0)  # per node over observed rows
            n_obs = np.isfinite(ae).sum(axis=0)
            for lvl in LEVELS:
                idx = [i for i, node in enumerate(h.nodes) if h.level_of[node] == lvl]
                nmae = mae[idx] / y_mean[idx]
                rows.append(
                    {
                        "model": model,
                        "method": mth,
                        "level": lvl,
                        "n_series": len(idx),
                        "n_origins": len(origins) - warmup,
                        "mae": float(np.nanmean(mae[idx])),
                        "nmae": float(np.nanmean(nmae)),
                        "n_scored": int(n_obs[idx].sum()),
                    }
                )
            coh = (
                np.nanmax(
                    np.abs(R @ np.eye(n)[:, [h.nodes.index(b) for b in h.bottom]] @ h.S.T - R)
                )
                if mth != "base"
                else np.nan
            )
            logger.info("%s / %s: coherence gap %.3g", model, mth, coh)
    out = pd.DataFrame(rows)
    path = outputs_dir(config, "hierarchy") / "reconciliation.csv"
    if path.exists():
        prev = pd.read_csv(path)
        prev = prev[~prev["model"].isin(models)]
        out = pd.concat([prev, out], ignore_index=True)
    out.to_csv(path, index=False)
    try:
        reconcile_probabilistic(config, models, methods)
        gsp_topology_summary(config, models[0] if models else "chronos2_ifs")
    except FileNotFoundError:
        pass
    return out


def _schaake_rank_indices(
    past_errors: np.ndarray | None, k: int, max_scen: int = 45
) -> np.ndarray | None:
    """Compute empirical cross-node quantile-level indices (m_scen x n) from recent past residuals."""
    if past_errors is None or len(past_errors) < max(2 * k, 18):
        return None
    fin_mask = np.isfinite(past_errors).mean(axis=1) > 0.5
    if int(fin_mask.sum()) < k:
        return None
    tail = past_errors[fin_mask][-max_scen:]
    m_scen = len(tail)
    with np.errstate(all="ignore"):
        med = np.nanmedian(tail, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(tail), tail, med[None, :])
    ranks = np.argsort(np.argsort(filled, axis=0), axis=0)  # m_scen x n
    return np.clip((ranks * k) // m_scen, 0, k - 1)  # m_scen x n in {0..k-1}


def reconcile_origin_quantiles(
    method: str,
    Qhat: np.ndarray,  # rows x n x K base quantiles at monotonic levels
    h: Hierarchy,
    shares: np.ndarray,
    past_errors: np.ndarray | None,
    *,
    P_override: np.ndarray | None = None,
    q_idx_override: np.ndarray | None = None,
) -> np.ndarray:
    """Coherent probabilistic quantile reconciliation (Panagiotelis et al. 2023; sample/quantile
    projection with non-crossing monotonicity enforcement).

    When ``past_errors`` has observed residuals across nodes, empirical Schaake rank reordering
    couples the base quantiles across the ``n`` nodes before applying ``S @ G``, preserving cross-node
    error dependence rather than assuming perfect comonotonicity across independent sites.
    """
    rows, n, k = Qhat.shape
    Q_sorted = np.sort(Qhat, axis=-1)
    if method == "base":
        return Q_sorted
    P = P_override if P_override is not None else _reconcile_matrix(method, h, shares, past_errors)
    if P is None:
        return np.full_like(Qhat, np.nan)
    q_idx = q_idx_override if q_idx_override is not None else _schaake_rank_indices(past_errors, k)
    if q_idx is not None:
        m_scen = q_idx.shape[0]
        # Vectorized draw extraction & single BLAS projection across all scenarios
        draws = Q_sorted[:, np.arange(n)[None, :], q_idx]  # rows x m_scen x n
        scen_rec = (draws.reshape(-1, n) @ P.T).reshape(rows, m_scen, n).transpose(0, 2, 1)
        if np.isnan(scen_rec).all():
            return np.full_like(Qhat, np.nan)
        taus = np.linspace(0.1, 0.9, k) if k == 9 else np.linspace(1 / (k + 1), k / (k + 1), k)
        out = np.quantile(scen_rec, taus, axis=-1).transpose(1, 2, 0)
        return np.maximum(0.0, np.sort(out, axis=-1))

    # Fallback before enough residual history exists: project each quantile slice at once
    proj = (Q_sorted.transpose(0, 2, 1).reshape(-1, n) @ P.T).reshape(rows, k, n).transpose(0, 2, 1)
    return np.maximum(0.0, np.sort(proj, axis=-1))


def base_quantiles(
    config: dict[str, Any], model: str, h: Hierarchy, qcols: list[str]
) -> tuple[pd.MultiIndex, np.ndarray]:
    """Load base quantile forecasts (rows x n x K) across all hierarchy levels."""
    frames = []
    for lvl in LEVELS:
        p = outputs_dir(config, lvl) / (
            "forecasts_baselines.parquet"
            if model in ("seasonal_naive", "profile_quantiles")
            else f"forecasts_{model}.parquet"
        )
        if not p.exists():
            raise FileNotFoundError(f"{model} has no {lvl}-level forecasts ({p})")
        f = pd.read_parquet(p, columns=["model", "site_code", "origin", "target", *qcols])
        frames.append(f[f["model"] == model])
    f = pd.concat(frames, ignore_index=True)
    f["origin"] = pd.to_datetime(f["origin"], utc=True)
    f["target"] = pd.to_datetime(f["target"], utc=True)
    q_arrays = []
    idx = None
    for qc in qcols:
        w = f.pivot_table(index=["origin", "target"], columns="site_code", values=qc)[h.nodes]
        if idx is None:
            idx = w.index
        q_arrays.append(w.reindex(idx).to_numpy(dtype="float64"))
    return idx, np.stack(q_arrays, axis=-1)


def reconcile_probabilistic(
    config: dict[str, Any], models: list[str], methods: list[str] | None = None
) -> pd.DataFrame:
    """Coherent probabilistic reconciliation across all hierarchy levels, scored on CRPS, 80%
    interval coverage, and coherent median nMAE."""
    from threadpoolctl import threadpool_limits

    methods = methods or METHODS
    quantiles = list(config.get("quantiles", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    q_arr = np.asarray(quantiles, dtype="float64")[None, :]
    qcols = [f"q{int(round(100 * q)):02d}" for q in quantiles]
    warmup = int(config.get("reconciliation", {}).get("warmup_origins", 8))
    share_days = int(config.get("reconciliation", {}).get("share_days", 28))
    h = build_hierarchy(config)
    mid_k = qcols.index("q50") if "q50" in qcols else len(qcols) // 2
    lo_k = qcols.index("q10") if "q10" in qcols else 0
    hi_k = qcols.index("q90") if "q90" in qcols else len(qcols) - 1

    # Static operators independent of origin/model
    dummy_shares = np.full(len(h.bottom), 1.0 / max(len(h.bottom), 1), dtype="float64")
    static_P = {
        mth: _reconcile_matrix(mth, h, dummy_shares, None)
        for mth in ("bottom_up", "ols", "wls_struct")
        if mth in methods
    }

    rows = []
    with threadpool_limits(int(config.get("reconciliation", {}).get("blas_threads", 4))):
        for model in models:
            idx, Qhat = base_quantiles(config, model, h, qcols)
            origin_vals = idx.get_level_values("origin")
            origins = sorted(origin_vals.unique())
            targets_all = idx.get_level_values("target")
            Y = h.y.reindex(targets_all).to_numpy(dtype="float64")
            errors_hist: list[np.ndarray] = []
            q_res = {mth: [] for mth in methods}
            scored = np.zeros(len(idx), dtype=bool)
            for k_i, o in enumerate(origins):
                mask = origin_vals == o
                qh = Qhat[mask]
                y = Y[mask]
                opos = int(h.y.index.searchsorted(o, side="right") - 1)
                shares = recent_shares(h, opos, share_days)
                past = np.concatenate(errors_hist) if errors_hist else None
                if k_i >= warmup:
                    scored |= mask
                    q_idx = _schaake_rank_indices(past, len(qcols))
                    for mth in methods:
                        q_res[mth].append(
                            reconcile_origin_quantiles(
                                mth,
                                qh,
                                h,
                                shares,
                                past,
                                P_override=static_P.get(mth),
                                q_idx_override=q_idx,
                            )
                        )
                err = qh[:, :, mid_k] - y
                has_any = np.isfinite(err).any(axis=1)
                if has_any.any():
                    errors_hist.append(err[has_any])

            y_s = Y[scored]
            y_mean = np.nanmean(y_s, axis=0)
            for mth in methods:
                Qr = np.concatenate(q_res[mth], axis=0)  # N_scored x n x K
                for lvl in LEVELS:
                    node_idx = [i for i, node in enumerate(h.nodes) if h.level_of[node] == lvl]
                    crps_list, ncrps_list, cov_list, nmae_list = [], [], [], []
                    for j in node_idx:
                        yj = y_s[:, j]
                        qj = Qr[:, j, :]
                        ok = np.isfinite(yj) & np.isfinite(qj).all(axis=1)
                        if ok.any() and y_mean[j] > 0:
                            diff = yj[ok, None] - qj[ok]
                            pb = np.where(diff >= 0.0, q_arr * diff, (q_arr - 1.0) * diff)
                            crps_val = float(2.0 * np.mean(pb))
                            crps_list.append(crps_val)
                            ncrps_list.append(crps_val / float(y_mean[j]))
                            cov_list.append(
                                float(np.mean((yj[ok] >= qj[ok, lo_k]) & (yj[ok] <= qj[ok, hi_k])))
                            )
                            nmae_list.append(
                                float(np.mean(np.abs(qj[ok, mid_k] - yj[ok])) / y_mean[j])
                            )
                    rows.append(
                        {
                            "model": model,
                            "method": mth,
                            "level": lvl,
                            "n_series": len(node_idx),
                            "crps_q": float(np.mean(crps_list)) if crps_list else np.nan,
                            "ncrps_q": float(np.mean(ncrps_list)) if ncrps_list else np.nan,
                            "coverage_80": float(np.mean(cov_list)) if cov_list else np.nan,
                            "median_nmae": float(np.mean(nmae_list)) if nmae_list else np.nan,
                        }
                    )
    out = pd.DataFrame(rows)
    out_path = outputs_dir(config, "hierarchy") / "reconciliation_probabilistic.csv"
    out.to_csv(out_path, index=False)
    return out


def gsp_topology_summary(config: dict[str, Any], model: str = "chronos2_ifs") -> pd.DataFrame:
    """Evaluate aggregate demand and working-day DUoS red-band (16:00-19:00) coincident peak
    forecasts grouped by physical NESO Grid Supply Point (GSP) zones vs NHS regions."""
    site_panel = load_panel({**config, "level": "site"})
    p = outputs_dir(config, "site") / f"forecasts_{model}.parquet"
    if not p.exists():
        raise FileNotFoundError(str(p))
    fc = pd.read_parquet(p, columns=["model", "site_code", "origin", "target", "point"])
    fc = fc[fc["model"] == model].copy()
    fc["target"] = pd.to_datetime(fc["target"], utc=True)
    fc_wide = fc.pivot_table(index="target", columns="site_code", values="point")
    sites = [s for s in site_panel.sites if s in fc_wide.columns]
    y_wide = site_panel.y_raw[sites].reindex(fc_wide.index)
    fc_wide = fc_wide[sites]

    local = fc_wide.index.tz_convert("Europe/London")
    is_red = (local.dayofweek < 5) & (local.hour >= 16) & (local.hour < 19)
    local_day = local.tz_localize(None).normalize()

    rows = []
    for scheme in ("gsp", "region"):
        grp = group_of(site_panel.site_meta.reindex(sites), scheme)
        for z_id, s_cols in grp.groupby(grp).groups.items():
            s_cols = list(s_cols)
            y_z = y_wide[s_cols].sum(axis=1, min_count=len(s_cols))
            f_z = fc_wide[s_cols].sum(axis=1, min_count=len(s_cols))
            ok = y_z.notna() & f_z.notna()
            if not ok.any() or y_z[ok].mean() <= 0:
                continue
            nmae = float(np.abs(f_z[ok] - y_z[ok]).mean() / y_z[ok].mean())
            # Red-band daily coincident peak error
            red_ok = ok & is_red
            if red_ok.any():
                y_rp = y_z[red_ok].groupby(local_day[red_ok]).max()
                f_rp = f_z[red_ok].groupby(local_day[red_ok]).max()
                red_peak_nmae = float(np.abs(f_rp - y_rp).sum() / y_rp.sum())
            else:
                red_peak_nmae = np.nan
            rows.append(
                {
                    "topology": scheme,
                    "zone": z_id,
                    "n_sites": len(s_cols),
                    "nmae": nmae,
                    "red_band_peak_nmae": red_peak_nmae,
                }
            )
    out = pd.DataFrame(rows)
    out_path = outputs_dir(config, "hierarchy") / "gsp_topology_summary.csv"
    out.to_csv(out_path, index=False)
    return out
