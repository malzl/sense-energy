"""Does the place of a hospital say anything after its type, size, age, CHP and temperature? National returns.

    python kriging_skill.py fit    <outcome> <year>     variance shares, range, likelihood tests, anisotropy, map
    python kriging_skill.py score  <outcome> <year>     left-out predictions, three designs
    python kriging_skill.py plain  <outcome> <year>     yes/no outcomes: reference without random effects
    python kriging_skill.py tables                      collect

Outcomes, and why a spatial process is plausible
  elec     electricity per m2: shared climate, grid and building tradition, regional energy teams
  heat     heating fuel per m2: exposure to wind and rain that temperature misses, regional building stock
  heat_steady   the same without trusts whose level changes more than threefold between the two returns
  load     peak as share of the electrical capacity: network constraints are regional (one distribution operator)
  over     overheating reported (yes/no): urban heat islands and heat waves are spatial
  failure  electrical failure among the main incidents (yes/no): storms and network faults are spatial
Designs
  trusts   whole trusts are left out: the neighbours belong to other trusts
  blocks   50 km squares are left out, together with every other site of the trusts found in them
  sites    single sites are left out: compares what the same trust tells with what the neighbours tell
Models: controls (with a trust effect in the variance), +space, +trust, +both, and 'usual' kriging without a trust effect.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from base import OUT, PRIVATE, YEARS, controls, interval, jumps, sites, trust_weights
from gp import crps, distance, fit, fit_binary, logscore, predict, predict_binary, surface
from scipy.stats import chi2

TMP = Path("/tmp/claude-1018/s/666138716090/scratchpad/places")
GAUSS, BINARY = ("elec", "heat", "load", "heat_steady"), ("over", "failure")
FOLDS = 10


def data(outcome, year):
    d = sites(year)
    if outcome.endswith(
        "_steady"
    ):  # without trusts whose level jumps between the years (added after the first results)
        outcome = outcome.removesuffix("_steady")
        d = d[~d.trust_code.isin(jumps(outcome)[0])]
    d = d[d[outcome].notna()].reset_index(drop=True)
    return (
        d,
        d[outcome].to_numpy(float),
        controls(d, outcome),
        d[["x", "y"]].to_numpy(),
        pd.factorize(d.trust_code)[0],
    )


def run_fit(outcome, year):
    d, y, X, xy, trust = data(outcome, year)
    row = dict(outcome=outcome, year=year, sites=len(y), trusts=trust.max() + 1)
    if outcome in GAUSS:
        m = {
            k: fit(y, X, xy, trust, use)
            for k, use in dict(
                none=(), trust=("trust",), space=("space",), both=("trust", "space")
            ).items()
        }
        p = m["both"]["params"]
        total = p["trust"] + p["space"] + p["noise"]
        row |= dict(
            sd_left=np.sqrt(total),
            trust_pct=100 * p["trust"] / total,
            space_pct=100 * p["space"] / total,
        )
        q = m["space"]["params"]
        row |= dict(
            usual_space_pct=100 * q["space"] / (q["space"] + q["noise"]),
            usual_range_km=3 * q["range"],
        )
        best = None  # anisotropy: angle and ratio on a grid, other parameters refitted
        for angle in np.pi / 6 * np.arange(6):
            for ratio in (2.0, 4.0):
                z = fit(y, X, xy, trust, start=p, aniso=(angle, ratio), maxiter=12)["loglik"]
                best = max(best or (-np.inf,), (z, np.degrees(angle), ratio))
        row |= dict(
            aniso_lr=2 * (best[0] - m["both"]["loglik"]), aniso_angle=best[1], aniso_ratio=best[2]
        )
        row["aniso_p"] = chi2.sf(max(row["aniso_lr"], 0), 2)
        if d.nhs.eq("LONDON").any():
            X2 = np.c_[X, d.nhs.eq("LONDON").to_numpy(float)]
            r = fit(y, X2, xy, trust, start=p)
            s = r["params"]
            row |= dict(
                space_pct_after_london=100
                * s["space"]
                / sum(s[k] for k in ("trust", "space", "noise")),
                london_pct=100 * np.expm1(r["beta"][-1]),
                london_se=100 * np.sqrt(r["beta_cov"][-1, -1]),
            )
        e, n = np.meshgrid(np.arange(130, 660, 10.0), np.arange(5, 660, 10.0))
        a, s = surface(m["both"], np.c_[e.ravel(), n.ravel()])
        pd.DataFrame(dict(x=e.ravel(), y=n.ravel(), pct=100 * np.expm1(a), sd=100 * s)).to_csv(
            OUT / f"surface_{outcome}_{year}.csv", index=False, float_format="%.4g"
        )
    else:
        m = {
            k: fit_binary(y, X, xy, trust, use)
            for k, use in dict(
                none=(), trust=("trust",), space=("space",), both=("trust", "space")
            ).items()
        }
        p = m["both"]["params"]
        total = p["trust"] + p["space"] + np.pi**2 / 3
        row |= dict(
            sd_left=np.sqrt(total),
            trust_pct=100 * p["trust"] / total,
            space_pct=100 * p["space"] / total,
        )
        q = m["space"]["params"]
        row |= dict(
            usual_space_pct=100 * q["space"] / (q["space"] + np.pi**2 / 3),
            usual_range_km=3 * q["range"],
        )
    row["range_km"] = 3 * p["range"]
    for label, small, large in (
        ("space", "trust", "both"),
        ("trust", "space", "both"),
        ("usual", "none", "space"),
    ):
        lr = 2 * (m[large]["loglik"] - m[small]["loglik"])
        row[f"lr_{label}"] = lr
        # variance on the boundary; the range exists only with a spatial term, so chi2(2) is an upper bound of the p value
        row[f"p_{label}"] = chi2.sf(max(lr, 0), 1 if label == "trust" else 2) / (
            2 if label == "trust" else 1
        )
    pd.DataFrame([row]).to_csv(TMP / f"fit_{outcome}_{year}.csv", index=False)
    print(
        {k: round(float(v), 3) if not isinstance(v, str) else v for k, v in row.items()}, flush=True
    )


def designs(d, trust, xy):
    rng = np.random.default_rng(20261227)
    fold = rng.permutation(trust.max() + 1) % FOLDS
    square = pd.factorize(pd.Series(np.floor(xy[:, 0] / 50) * 1000 + np.floor(xy[:, 1] / 50)))[0]
    block = rng.permutation(square.max() + 1) % FOLDS
    single = rng.permutation(len(d)) % FOLDS
    for k in range(FOLDS):
        yield "trusts", k, fold[trust] != k, fold[trust] == k, trust
        b = block[square] == k
        yield "blocks", k, ~b & ~np.isin(trust, np.unique(trust[b])), b, square
        yield "sites", k, single != k, single == k, trust


def run_score(outcome, year):
    d, y, X, xy, trust = data(outcome, year)
    gauss, rows = outcome in GAUSS, []
    use = dict(both=("trust", "space"), trust=("trust",), usual=("space",))
    f = fit if gauss else fit_binary
    start = {k: f(y, X, xy, trust, u)["params"] for k, u in use.items()}
    for design, k, a, b, unit in designs(d, trust, xy):
        near = distance(xy[b], xy[a])
        near[trust[b][:, None] == trust[a][None]] = np.inf
        base = dict(design=design, row=np.flatnonzero(b), unit=unit[b], y=y[b], km=near.min(1))
        m = {
            n: f(y[a], X[a], xy[a], trust[a], u, start=start[n], maxiter=15) for n, u in use.items()
        }
        nobody = np.full(b.sum(), -1)  # a site whose trust is unknown
        # 'space': spatial part only. In the design 'sites' near sites of the own trust count as neighbours, not as own trust
        for label, model, t in (
            ("controls", "trust", nobody),
            ("space", "both", nobody),
            ("trust", "trust", trust[b]),
            ("both", "both", trust[b]),
            ("usual", "usual", nobody),
        ):
            if design != "sites" and label in ("trust", "both"):
                continue
            z = dict(base, model=label)
            if gauss:
                mean, var = predict(m[model], X[b], xy[b], t)
                z |= dict(
                    mean=mean,
                    var=var,
                    crps=crps(y[b], mean, var),
                    log=logscore(y[b], mean, var),
                    square=(y[b] - mean) ** 2,
                    inside=(np.abs(y[b] - mean) <= 1.6449 * np.sqrt(var)).astype(float),
                )
            else:
                p = predict_binary(m[model], X[b], xy[b], t)
                z |= dict(mean=p, log=-np.log(np.where(y[b] > 0, p, 1 - p)), square=(y[b] - p) ** 2)
            rows.append(pd.DataFrame(z))
        print(
            outcome,
            year,
            design,
            k,
            a.sum(),
            b.sum(),
            {q: round(float(v), 3) for q, v in m["both"]["params"].items()},
            flush=True,
        )
    pd.concat(rows).to_parquet(PRIVATE / f"places_scores_{outcome}_{year}.parquet")


def run_plain(outcome, year):
    """Yes/no outcomes: logistic regression without any random effect, same folds. The reference of the tables.

    The model with a trust variance predicts too many events for an unknown trust (11 to 14 % instead of 7 to 9 %), so it
    would be too easy to beat.
    """
    d, y, X, xy, trust = data(outcome, year)
    rows = []
    for design, _, a, b, unit in designs(d, trust, xy):
        m = fit_binary(y[a], X[a], xy[a], trust[a], use=())
        p = predict_binary(m, X[b], xy[b], np.full(b.sum(), -1))
        near = distance(xy[b], xy[a])
        near[trust[b][:, None] == trust[a][None]] = np.inf
        rows.append(
            pd.DataFrame(
                dict(
                    design=design,
                    row=np.flatnonzero(b),
                    unit=unit[b],
                    y=y[b],
                    km=near.min(1),
                    model="controls",
                    mean=p,
                    log=-np.log(np.where(y[b] > 0, p, 1 - p)),
                    square=(y[b] - p) ** 2,
                )
            )
        )
    pd.concat(rows).to_parquet(PRIVATE / f"places_scores_{outcome}_{year}_plain.parquet")
    print("plain", outcome, year, flush=True)


def auc(y, p, w):
    o = np.argsort(p)
    w = w[:, o]
    pos, neg = w * (y[o] > 0), w * (y[o] == 0)
    return (pos * (np.cumsum(neg, 1) - neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def tables():
    pd.concat([pd.read_csv(f) for f in sorted(TMP.glob("fit_*.csv"))]).to_csv(
        OUT / "kriging_variance.csv", index=False, float_format="%.5g"
    )
    rows, _cover, dist = [], [], []
    for outcome in GAUSS + BINARY:
        for year in YEARS:
            file = PRIVATE / f"places_scores_{outcome}_{year}.parquet"
            if not file.exists():
                continue
            s = pd.read_parquet(file)
            plain = PRIVATE / f"places_scores_{outcome}_{year}_plain.parquet"
            if outcome in BINARY:
                if not plain.exists():
                    continue
                s = pd.concat(
                    [
                        s.replace({"model": {"controls": "controls, trust variance"}}),
                        pd.read_parquet(plain),
                    ]
                )
            for design, g in s.groupby("design"):
                g = {k: v.set_index("row").sort_index() for k, v in g.groupby("model")}
                c = g["controls"]
                W = trust_weights(c.unit)
                for label, v in g.items():
                    r = dict(
                        outcome=outcome,
                        year=year,
                        design=design,
                        model=label,
                        sites=len(v),
                        groups=c.unit.nunique(),
                    )
                    for score in ("crps", "log", "square"):
                        if score not in v or v[score].isna().all():
                            continue
                        a, b = W @ v[score].to_numpy(), W @ c[score].to_numpy()
                        r[score] = v[score].mean()
                        gain = (b - a) / W.sum(1) if score == "log" else 100 * (1 - a / b)
                        q = interval(gain)
                        r |= {
                            f"{score}_gain": q["estimate"],
                            f"{score}_lo95": q["lo95"],
                            f"{score}_hi95": q["hi95"],
                        }
                    if outcome in GAUSS:
                        q = interval(100 * (W @ v.inside.to_numpy()) / W.sum(1))
                        r |= dict(
                            cover90=q["estimate"],
                            cover90_lo95=q["lo95"],
                            cover90_hi95=q["hi95"],
                            width90=2 * 1.6449 * np.sqrt(v["var"]).mean(),
                        )
                    else:
                        q = interval(auc(v.y.to_numpy(), v["mean"].to_numpy(), W))
                        r |= dict(
                            auc=q["estimate"],
                            auc_lo95=q["lo95"],
                            auc_hi95=q["hi95"],
                            predicted_pct=100 * v["mean"].mean(),
                            observed_pct=100 * v.y.mean(),
                        )
                    rows.append(r)
                if design == "trusts" and outcome in GAUSS:
                    v = g["space"]
                    for lo, hi in ((0, 0.1), (0.1, 1), (1, 3), (3, 10), (10, 400)):
                        o = v.km.between(lo, hi, inclusive="left").to_numpy()
                        if o.sum() < 30:
                            continue
                        q = interval(
                            100
                            * (
                                1
                                - (W[:, o] @ v.crps.to_numpy()[o])
                                / (W[:, o] @ c.crps.to_numpy()[o])
                            )
                        )
                        dist.append(
                            dict(
                                outcome=outcome,
                                year=year,
                                km_from=lo,
                                km_to=hi,
                                sites=int(o.sum()),
                                **q,
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "kriging_skill.csv", index=False, float_format="%.5g")
    pd.DataFrame(dist).to_csv(OUT / "kriging_skill_distance.csv", index=False, float_format="%.5g")
    print(pd.read_csv(OUT / "kriging_variance.csv").T.to_string())
    show = [
        c
        for c in out
        if "gain" in c
        or "lo95" in c
        or "hi95" in c
        or c in ("outcome", "year", "design", "model", "sites", "auc", "cover90")
    ]
    print(out[show].round(3).to_string())
    print(pd.DataFrame(dist).round(1).to_string())


if __name__ == "__main__":
    TMP.mkdir(exist_ok=True, parents=True)
    {"fit": run_fit, "score": run_score, "plain": run_plain, "tables": tables}[sys.argv[1]](
        *sys.argv[2:]
    )
