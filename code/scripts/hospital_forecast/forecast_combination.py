"""Ways to combine probability forecasts: means of quantiles, pools of probabilities, angles.

Each component is the scored forecast of the benchmark: 13 quantiles (spatial.LEVELS) with a
piecewise-linear quantile function and constant tails, the distribution that uncertainty.crps
scores. A combination returns the same 13 quantiles, scored the same way.

Methods for components i with weights w_i (sum one):
  horizontal  Q(p) = sum_i w_i Q_i(p)                      (quantile averaging, Vincentization)
  geometric   Q(p) = prod_i Q_i(p)^w_i                     (power mean r = 0 of the quantiles)
  harmonic    Q(p) = 1 / sum_i (w_i / Q_i(p))              (power mean r = -1)
  linear pool F(x) = sum_i w_i F_i(x)                      (vertical averaging)
  log pool    f(x) proportional to prod_i f_i(x)^w_i      (logarithmic opinion pool)
  angular     average along lines at angle theta between horizontal (0 deg) and vertical (90 deg)
              (Taylor and Meng, Management Science 2025, doi:10.1287/mnsc.2024.05558, eq. 3/4)

Angular combining is exact here. In units x' = x / s, where s is the range from the lowest 5%
to the highest 95% quantile of the components for the reading (the unit length of the paper's
section 3.4), a line through c meets component i where Q_i(u)/s + u cot(theta) = c. That map
is piecewise linear in u with the 15 knots of the component, so the intersection u_i(c) is
piecewise linear in c, and so is the combined point (sum_i w_i x'_i, sum_i w_i u_i). The combined
quantiles at the 13 levels follow by linear interpolation over the union of the knots. theta =
90 deg uses cot = 1e-9 (the constant tails are atoms of 5% each); theta = 0 is the quantile mean.

The log pool needs densities, so its components get linear tails to 0 and 1 (slope of the last
segment, lower end at least zero) instead of the atoms; with no common support it falls back to
the linear pool (counted).

Rolling choice of the weight and the angle: for each target date, the candidate with the lowest
site-scaled CRPS on earlier scheduled test dates whose readings ended before the issue day
(target date at most issue date minus one day), as in calibration_recal.py. With fewer than four
such dates, the equal-weight quantile mean is issued.

Outputs in results/experiments/hospital_forecast/main/combination/: scores.csv, paired.csv,
choices.csv, blocks_dXX.npz, protocol.json.
"""

import argparse
import json
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from design import load  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import LEADS, path_for  # noqa: E402
from spatial import LEVELS  # noqa: E402
from uncertainty import crps  # noqa: E402

KNOTS = np.r_[0.0, LEVELS, 1.0]
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 2)
ANGLES = (0, 15, 30, 45, 60, 75, 90)
MIN_DATES = 4
CHUNK = 40_000
FLOOR = 1e-3  # kWh, for the geometric and harmonic means of quantiles
SETS = {
    "large_tree": ("large_c32768", "lgb_q_calendar"),
    "large_timestral": ("large_c32768", "timestral_c32768"),
    "five": ("large_c32768", "chronos3_c32768", "timestral_c32768", "lgb_q_calendar", "lear"),
}


# ------------------------------------------------------------------------------------------
# Components on the scored readings
# ------------------------------------------------------------------------------------------
def components(out, panel, lead, names):
    rid, slots = np.where(panel.mask)
    grids = {}
    for name in names:
        if name in ("lgb_q_calendar", "lear"):
            grids[name] = np.load(path_for(out, name, lead), mmap_mode="r")[panel.mask]
            continue
        folder = "native" if name.startswith(("large", "chronos3")) else "rival_endpoints"
        stem = name if folder == "native" else name + "_native"
        with np.load(out / f"chronos3/{folder}/d{lead:02d}/{stem}.npz") as a:
            levels = np.round(a["levels"], 6)
            ids = [list(levels).index(round(v, 6)) for v in LEVELS]
            pos = pd.Index(a["row"]).get_indexer(rid)
            assert (pos >= 0).all()
            grids[name] = a["forecast"][pos, slots][:, ids]
    for name, q in grids.items():
        q = np.maximum.accumulate(np.asarray(q, dtype=np.float64), axis=1)
        assert np.isfinite(q).all(), name
        grids[name] = q
    return grids


# ------------------------------------------------------------------------------------------
# Combination methods (rows x components x 13 -> rows x 13)
# ------------------------------------------------------------------------------------------
def batched_interp(x, xp, fp, left=False):
    """Row-wise linear interpolation; xp nondecreasing along the last axis, clamped ends.
    left=True inverts a CDF with the usual quantile, inf{x: F(x) >= level}, on flat parts."""
    m = xp.shape[-1]
    below = xp[:, None, :] < x[:, :, None] if left else xp[:, None, :] <= x[:, :, None]
    idx = np.clip(below.sum(-1) - 1, 0, m - 2)
    x0 = np.take_along_axis(xp, idx, 1)
    x1 = np.take_along_axis(xp, idx + 1, 1)
    f0 = np.take_along_axis(fp, idx, 1)
    f1 = np.take_along_axis(fp, idx + 1, 1)
    span = x1 - x0
    t = np.where(span > 0, (x - x0) / np.where(span > 0, span, 1), 0.0)
    out = f0 + np.clip(t, 0, 1) * (f1 - f0)
    out = np.where(x <= xp[:, :1], fp[:, :1], out)
    return np.where(x > xp[:, -1:] if left else x >= xp[:, -1:], fp[:, -1:], out)


def power_mean(q, w, r):
    if r == 1:
        return np.einsum("nkl,k->nl", q, w)
    q = np.maximum(q, FLOOR)
    if r == 0:
        return np.exp(np.einsum("nkl,k->nl", np.log(q), w))
    return np.einsum("nkl,k->nl", q**r, w) ** (1 / r)


def angular(q, w, theta):
    """Taylor and Meng's angular combination, exact for piecewise-linear quantile functions."""
    if theta == 0:
        return power_mean(q, w, 1)
    cot = 1e-9 if theta == 90 else 1 / np.tan(np.deg2rad(theta))
    n, k, _ = q.shape
    s = np.maximum(q[:, :, -1].max(1) - q[:, :, 0].min(1), 1e-6)[:, None, None]
    ext = np.concatenate([q[:, :, :1], q, q[:, :, -1:]], axis=2) / s  # constant tails
    g = ext + KNOTS * cot  # n, k, 15: strictly increasing
    c = np.sort(g.reshape(n, -1), axis=1)
    u = np.zeros_like(c)
    for i in range(k):
        u += w[i] * batched_interp(c, g[:, i], np.broadcast_to(KNOTS, (n, len(KNOTS))))
    x = c - u * cot
    level = np.broadcast_to(LEVELS, (n, len(LEVELS)))
    return batched_interp(level, u, x, left=True) * s[:, :, 0]


def log_pool(q, w):
    n, k, _ = q.shape
    lo = np.maximum(q[:, :, 0] - (q[:, :, 1] - q[:, :, 0]), 0)
    hi = q[:, :, -1] + (q[:, :, -1] - q[:, :, -2])
    ext = np.concatenate([lo[:, :, None], q, hi[:, :, None]], axis=2)
    s = np.maximum(ext[:, :, -1].max(1) - ext[:, :, 0].min(1), 1e-6)
    ext = ext + np.arange(15) * 1e-9 * s[:, None, None]  # no zero-width segment
    x = np.sort(ext.reshape(n, -1), axis=1)
    mid = (x[:, 1:] + x[:, :-1]) / 2
    logf = np.zeros_like(mid)
    inside = np.ones(mid.shape, bool)
    for i in range(k):
        seg = np.clip((ext[:, i][:, None, :] <= mid[:, :, None]).sum(-1) - 1, 0, 13)
        a = np.take_along_axis(ext[:, i], seg, 1)
        b = np.take_along_axis(ext[:, i], seg + 1, 1)
        inside &= (mid >= ext[:, i, :1]) & (mid <= ext[:, i, -1:])
        density = np.diff(KNOTS)[seg] / (b - a)
        logf += w[i] * np.log(density)
    mass = np.where(inside, np.exp(logf - logf.max(1, keepdims=True)), 0) * np.diff(x, axis=1)
    cdf = np.concatenate([np.zeros((n, 1)), np.cumsum(mass, 1)], axis=1)
    total = cdf[:, -1:]
    ok = total[:, 0] > 0
    cdf = cdf / np.where(total > 0, total, 1)
    level = np.broadcast_to(LEVELS, (n, len(LEVELS)))
    pooled = batched_interp(level, cdf, x, left=True)
    if not ok.all():
        pooled[~ok] = angular(q[~ok], w, 90)
    return pooled, int((~ok).sum())


def combine(q, w, method):
    """q: rows x components x 13. Returns rows x 13 and the number of log-pool fallbacks."""
    out = np.empty((q.shape[0], len(LEVELS)))
    fallback = 0
    for a in range(0, q.shape[0], CHUNK):
        part = q[a : a + CHUNK]
        if method == "geometric":
            out[a : a + CHUNK] = power_mean(part, w, 0)
        elif method == "harmonic":
            out[a : a + CHUNK] = power_mean(part, w, -1)
        elif method == "log_pool":
            out[a : a + CHUNK], f = log_pool(part, w)
            fallback += f
        else:  # "angle_<deg>"
            out[a : a + CHUNK] = angular(part, w, int(method.split("_")[1]))
    return np.maximum.accumulate(out, axis=1), fallback


# ------------------------------------------------------------------------------------------
# Study
# ------------------------------------------------------------------------------------------
def candidates(k):
    if k == 2:
        return [(w, t) for w in WEIGHTS for t in ANGLES]
    return [(None, t) for t in ANGLES]


def weights_for(w, k):
    return np.full(k, 1 / k) if w is None else np.array([w, 1 - w])


def run(leads, sets, dest):
    out, issues, arrays = load("main")
    test = issues.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    rid, _ = np.where(panel.mask)
    assert (len(rid), panel.ns, panel.dates) == (239703, 77, 69)
    day = test.day.to_numpy()[rid]
    dates = np.sort(np.unique(day))
    date_id = np.searchsorted(dates, day)
    site_id = panel.site
    y = panel.y
    ysum = np.zeros((len(dates), panel.ns))
    np.add.at(ysum, (date_id, site_id), y)
    full = np.full((*panel.mask.shape, len(LEVELS)), np.nan)
    scores, paired, choices = [], [], []
    dest.mkdir(parents=True, exist_ok=True)

    def evaluate(name, lead, setname, grid, ref_blocks=None, extra=None):
        full[panel.mask] = grid
        result, blocks = panel.evaluate(full)
        scores.append(dict(lead=lead, set=setname, method=name, **result, **(extra or {})))
        if ref_blocks is not None:
            for r in panel.compare({"site_ncrps": blocks["site_ncrps"]}, ref_blocks):
                paired.append(dict(lead=lead, set=setname, method=name, reference="large", **r))
        return blocks

    for lead in leads:
        names = sorted({n for s in sets for n in SETS[s]})
        comp = components(out, panel, lead, names)
        saved = {}
        ref = evaluate("large_c32768", lead, "single", comp["large_c32768"])
        saved["large_c32768"] = ref["site_ncrps"]
        for name in names:
            if name != "large_c32768":
                saved[name] = evaluate(name, lead, "single", comp[name], ref)["site_ncrps"]
        issue = dates - np.timedelta64(lead, "D")
        for setname in sets:
            members = SETS[setname]
            q = np.stack([comp[m] for m in members], axis=1)
            k = len(members)
            equal = np.full(k, 1 / k)
            for method in ("angle_0", "geometric", "harmonic", "angle_45", "angle_90", "log_pool"):
                grid, fallback = combine(q, equal, method)
                b = evaluate(method, lead, setname, grid, ref, dict(fallback=fallback))
                saved[f"{setname}:{method}"] = b["site_ncrps"]
                print(lead, setname, method, round(scores[-1]["site_ncrps"], 4), flush=True)
            # rolling choice of weight and angle on earlier test dates
            cand = candidates(k)
            loss = np.zeros((len(cand), len(dates), panel.ns))
            for c, (w, t) in enumerate(cand):
                grid, _ = combine(q, weights_for(w, k), f"angle_{t}")
                np.add.at(loss[c], (date_id, site_id), crps(y, grid, LEVELS))
            variants = {
                "rolling_angle": [c for c, (w, _) in enumerate(cand) if w in (None, 0.5)],
                "rolling_weight": [c for c, (_, t) in enumerate(cand) if t == 0],
                "rolling_both": list(range(len(cand))),
            }
            default = next(c for c, (w, t) in enumerate(cand) if w in (None, 0.5) and t == 0)
            for variant, allowed in variants.items():
                if k > 2 and variant != "rolling_angle":
                    continue
                pick = np.full(len(dates), default)
                for d, target in enumerate(dates):  # noqa: B007
                    known = dates <= issue[d] - np.timedelta64(1, "D")
                    if known.sum() < MIN_DATES:
                        continue
                    sl = loss[allowed][:, known].sum(1)
                    yy = ysum[known].sum(0)
                    active = yy > 0
                    value = (sl[:, active] / yy[active]).mean(1)
                    pick[d] = allowed[int(np.argmin(value))]
                grid = np.empty((len(y), len(LEVELS)))
                for c in np.unique(pick):
                    rows = np.isin(date_id, np.where(pick == c)[0])
                    w, t = cand[c]
                    grid[rows], _ = combine(q[rows], weights_for(w, k), f"angle_{t}")
                b = evaluate(variant, lead, setname, grid, ref)
                saved[f"{setname}:{variant}"] = b["site_ncrps"]
                for d, target in enumerate(dates):
                    w, t = cand[pick[d]]
                    choices.append(
                        dict(
                            lead=lead,
                            set=setname,
                            variant=variant,
                            date=str(target)[:10],
                            weight_first=w,
                            angle=t,
                            fitted=pick[d] != default or None,
                        )
                    )
                print(lead, setname, variant, round(scores[-1]["site_ncrps"], 4), flush=True)
            # in-sample curve over the angle at equal weights (for the figure only)
            for c, (w, t) in enumerate(cand):
                if w in (None, 0.5):
                    active = ysum.sum(0) > 0
                    value = 100 * (loss[c].sum(0)[active] / ysum.sum(0)[active]).mean()
                    scores.append(
                        dict(
                            lead=lead,
                            set=setname,
                            method=f"curve_{t}",
                            site_ncrps=value,
                            curve=True,
                        )
                    )
            # quantile mean against the best single member, and angle against the quantile mean
            for a, b in (
                (f"{setname}:rolling_angle", f"{setname}:angle_0"),
                (f"{setname}:angle_90", f"{setname}:angle_0"),
                (f"{setname}:geometric", f"{setname}:angle_0"),
                (f"{setname}:harmonic", f"{setname}:angle_0"),
                (f"{setname}:log_pool", f"{setname}:angle_0"),
            ):
                diff = {"site_ncrps": saved[a]}
                for r in panel.compare(diff, {"site_ncrps": saved[b]}):
                    paired.append(
                        dict(
                            lead=lead,
                            set=setname,
                            method=a.split(":")[1],
                            reference=b.split(":")[1],
                            **r,
                        )
                    )
        np.savez(
            dest / f"blocks_d{lead:02d}.npz", **{k.replace(":", "__"): v for k, v in saved.items()}
        )
        for name, frame in (("scores", scores), ("paired", paired), ("choices", choices)):
            pd.DataFrame(frame).to_csv(dest / f"{name}.csv", index=False)
    protocol = dict(
        levels=LEVELS.tolist(),
        weights=WEIGHTS.tolist(),
        angles=list(ANGLES),
        sets=SETS,
        min_dates=MIN_DATES,
        rule="target date <= issue date - 1 day; expanding window",
        default="equal weights, quantile mean (angle 0)",
        floor_kwh=FLOOR,
        angular_scale="per reading: highest 95% minus lowest 5% quantile of the components",
        log_pool_tails="linear to 0 and 1 with the slope of the last segment, lower end >= 0",
        reference="Taylor and Meng (2025), Management Science, doi:10.1287/mnsc.2024.05558",
    )
    (dest / "protocol.json").write_text(json.dumps(protocol, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leads", nargs="+", type=int, default=list(LEADS))
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[3] / "results/experiments/hospital_forecast/main"
    run(args.leads, args.sets, out / "combination")


if __name__ == "__main__":
    main()
