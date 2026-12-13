"""Site visits and traffic: do the forecasts react on exceptional days, and is the reaction adequate?

2024 study: 31 sites in 15 trusts, daily issues, test 1 November to 31 December 2024, one and two
days ahead. The visit inputs are past days only: at lead L the last complete day is the target day
minus L + 1 days, and the matching weekday is one week (or more) before. A model can react only to
an unusual day that is already in its inputs.

Exceptional input day: the visit count on the last complete day at most 50% (or 70%) of its usual
level, the median of the same weekday one to four weeks before.

Reaction (does the model react?):
- Tree-based model: the median LightGBM model of the input ladder (weather_visits) is fitted again
  with the same settings (it matches the archived forecasts). On the same model we set both visit
  inputs to their usual level and take the change of the daily mean forecast. This removes the
  training noise of a comparison between two separately trained models. Partial dependence: the last
  complete day at 25% to 200% of usual, all else fixed. TreeSHAP share of the visit inputs.
- Foundation models (Chronos-2, Timestral, T0-gamma; one day ahead, old covariate runs): forecast
  with past visits minus forecast without; both runs are deterministic, so the difference is the
  effect of the covariate. The small TimeXer-style transformer is left out: its two runs are
  separate trainings.

Adequacy (is the reaction large enough?): reading minus forecast of each model, in % of the usual
import, against the other sites on the same date (date fixed effect), on exceptional rows minus the
other rows. An adequate visit input would remove this gap. Site-day errors and changes are capped
at +-30% of usual import: a few sites have meter faults (errors up to +1,600%), and without the cap
these faults, which fall on ordinary rows, make the exceptional rows look 4.5 points too high.
Second check on all 2024 days (April to December): demand against the other sites on the same
date, by the visits two days before (same cap).

Traffic: the tree-based input is the median of the same weekday 10 to 17 weeks before, so a sudden
change cannot enter it; we give its partial dependence and spread.

95% intervals: 999 bootstrap draws of whole sites (31 clusters, seed 413). The test period has only
about five 14-day date blocks, so we resample sites, not dates.

Writes the cache in results/experiments/hospital_forecast/mobility/covariate_response/,
figures/covariate_response.pdf (input days, reaction by model, partial dependence),
figures/covariate_response_error.pdf (demand after a drop, needed against given change, error by
model) and covariate_response_values.tex. Use --recompute to refit the models (about 10 minutes, 2 threads).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402

WIDTH, HEIGHT = 145.6, 53.0
SEED, DRAWS = 413, 999
CACHE = ROOT / "results/experiments/hospital_forecast/mobility/covariate_response"
DROP, LOW = 0.5, 0.7
CAP = 30.0  # % of usual import; site-day errors beyond this are meter faults
EDGES = (0, 0.5, 0.7, 1.3, 2.0, np.inf)
BIN_LABELS = ("≤50", "50–70", "70–130", "130–200", ">200")
MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FOUNDATION = {"chronos2": "Chronos-2", "timestral": "Timestral", "t0gamma": "T0-gamma"}
VISIT_FIELDS = ["visits_last_complete_day", "visits_last_matching_weekday"]
ROAD_FIELDS = ["historical_road_flow"]
CHRISTMAS = ("2024-12-20", "2025-01-02")
VALUES = {}


def value(name, text):
    assert name.isalpha(), name
    if re.fullmatch(r"-\d[\d.,]*", text):
        text = "$-$" + text[1:]
    VALUES["Vx" + name] = text


def signed(x, digits=1):
    text = f"{x:+.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("+", "$+$").replace("-", "$-$")


# ------------------------------------------------------------------------------------------
# Site-cluster bootstrap
# ------------------------------------------------------------------------------------------


class Sites:
    """Bootstrap weights over whole sites; statistics are ratios of weighted site sums."""

    def __init__(self, site):
        self.codes, self.ix = np.unique(np.asarray(site), return_inverse=True)
        n = len(self.codes)
        rng = np.random.default_rng(SEED)
        self.w = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float)

    def sums(self, x):
        x = np.asarray(x, float)
        x = x.reshape(len(self.ix), -1)
        out = np.zeros((len(self.codes), x.shape[1]))
        np.add.at(out, self.ix, np.nan_to_num(x))
        return out

    def mean(self, x, m=None):
        """Mean of x over rows m, with interval. x may have extra columns (e.g. hours)."""
        x = np.asarray(x, float).reshape(len(self.ix), -1)
        m = np.ones(len(self.ix), bool) if m is None else np.asarray(m, bool)
        ok = np.isfinite(x) & m[:, None]
        s, n = self.sums(np.where(ok, x, 0)), self.sums(ok)
        est = s.sum(0) / n.sum(0)
        draws = (self.w @ s) / (self.w @ n)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        return np.squeeze(np.stack([est, lo, hi]))

    def gap(self, x, m, ref):
        """Mean over rows m minus mean over rows ref, with interval."""
        x = np.asarray(x, float).reshape(len(self.ix), -1)
        parts = []
        for mask in (m, ref):
            ok = np.isfinite(x) & np.asarray(mask, bool)[:, None]
            parts.append((self.sums(np.where(ok, x, 0)), self.sums(ok)))
        (s1, n1), (s0, n0) = parts
        est = s1.sum(0) / n1.sum(0) - s0.sum(0) / n0.sum(0)
        draws = (self.w @ s1) / (self.w @ n1) - (self.w @ s0) / (self.w @ n0)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        return np.squeeze(np.stack([est, lo, hi]))

    def slope(self, x, y):
        """Least-squares slope through the origin (inputs already demeaned), with interval."""
        ok = np.isfinite(x) & np.isfinite(y)
        sxy, sxx = self.sums(np.where(ok, x * y, 0))[:, 0], self.sums(np.where(ok, x * x, 0))[:, 0]
        est = sxy.sum() / sxx.sum()
        draws = (self.w @ sxy) / (self.w @ sxx)
        return np.array([est, *np.percentile(draws, [2.5, 97.5])])


def demean(x, *groups, rounds=30):
    """Remove group means (date, or date and site by alternating projections)."""
    x = pd.Series(np.asarray(x, float))
    for _ in range(rounds if len(groups) > 1 else 1):
        for g in groups:
            x = x - x.groupby(np.asarray(g)).transform("mean")
    return x.to_numpy()


# ------------------------------------------------------------------------------------------
# Compute (slow): refits, reactions, errors, data relation
# ------------------------------------------------------------------------------------------


def usual(panel):
    """Median of the same weekday one to four weeks before."""
    return pd.concat([panel.shift(7 * w) for w in (1, 2, 3, 4)]).groupby(level=0).median()


def fit_median(x, y, scale, split, ok):
    import lightgbm as lgb
    from horizon_baselines import SEED as FIT_SEED
    from horizon_baselines import TRAIN_LIMIT

    train = np.flatnonzero((split == "train") & ok)
    if len(train) > TRAIN_LIMIT:
        train = np.sort(np.random.default_rng(FIT_SEED).choice(train, TRAIN_LIMIT, replace=False))
    val = (split == "validation") & ok
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.5,
        n_estimators=275,
        num_leaves=31,
        min_child_samples=60,
        max_bin=127,
        learning_rate=0.06,
        random_state=FIT_SEED,
        n_jobs=2,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(
        x.iloc[train],
        y[train] / scale[train],
        eval_set=[(x.loc[val], y[val] / scale[val])],
        eval_metric="quantile",
        callbacks=[lgb.early_stopping(22, verbose=False)],
    )
    return model


def compute():
    from design import load, positions
    from horizon_baselines import features, manifest, mobility_features
    from horizon_design import path_for
    from horizon_weather import temperature
    from updated_mobility import source

    out, k, a = load("mobility")
    visits, _, _, crosswalk = source()
    visits = visits[crosswalk.to_numpy()].set_axis(crosswalk.index, axis=1)
    usual_visits = usual(visits)
    names = pd.read_csv(out / "roster.csv").site
    local = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert("Europe/London")
    local_day = local.tz_localize(None).normalize()
    y_all = pd.DataFrame(a["y"], columns=names)
    daily = y_all.groupby(local_day).mean().where(y_all.notna().groupby(local_day).sum() >= 44)
    usual_daily = usual(daily)

    rows, fits = [], {}
    for lead in (1, 2):
        frame = manifest("mobility", k, a, lead, out)
        x, _, scale, y, valid = features(frame, a)
        temp = temperature(frame, a, lead)
        x["issued_temperature"] = temp.ravel()
        x["heating_degree"] = np.maximum(15.5 - temp, 0).ravel()
        x["cooling_degree"] = np.maximum(temp - 18.0, 0).ravel()
        act = mobility_features(frame, lead)
        split = np.repeat(frame.split.to_numpy(), 50)
        ok = valid & np.isfinite(y)
        is_test = frame.split.eq("test").to_numpy()
        flat = split == "test"
        tf = frame[is_test].reset_index(drop=True)
        actt = act[is_test].reset_index(drop=True)
        _, vt = positions(tf)
        yt = y.reshape(-1, 50)[is_test]
        st = scale.reshape(-1, 50)[is_test]
        assert np.array_equal(vt, valid.reshape(-1, 50)[is_test])

        def look(panel, days, tf=tf):
            return panel.stack().reindex(pd.MultiIndex.from_arrays([days, tf.site])).to_numpy()

        u_in = look(usual_visits, tf.day - pd.Timedelta(days=lead + 1))
        u_wk = look(usual_visits, tf.day - pd.Timedelta(weeks=lead // 7 + 1))
        level = look(usual_daily, tf.day)
        seen = np.expm1(actt["visits_last_complete_day"].to_numpy())
        ratio = seen / u_in

        def mean_valid(v, vt=vt):
            return np.nanmean(np.where(vt, v, np.nan), axis=1)

        forecasts = {
            "tree_w": np.load(path_for(out, "lgb_q_weather", lead))[..., 6],
            "tree_wv": np.load(out / f"input_ladder/d{lead:02d}/weather_visits.npy")[..., 6],
            "tree_wr": np.load(out / f"input_ladder/d{lead:02d}/weather_roads.npy")[..., 6],
        }
        if lead == 1:
            for fam in FOUNDATION:
                for stage in ("weather", "visits"):
                    forecasts[f"{fam}_{stage}"] = np.load(out / f"{fam}_{stage}.npy")
        table = pd.DataFrame(
            {"lead": lead, "day": tf.day, "site": tf.site, "ratio": ratio, "level": level}
        )
        for name, f in forecasts.items():
            assert f.shape == yt.shape, (name, f.shape)
            table[f"err_{name}"] = mean_valid(yt - f) / level * 100
        if lead == 1:
            for fam in FOUNDATION:
                table[f"react_{fam}"] = (
                    mean_valid(forecasts[f"{fam}_visits"] - forecasts[f"{fam}_weather"])
                    / level
                    * 100
                )

        # Tree-based model with visits, fitted again: one model, inputs changed.
        xv = x.assign(**{c: np.repeat(act[c].to_numpy(), 50) for c in VISIT_FIELDS})
        mv = fit_median(xv, y, scale, split, ok)
        xt = xv.loc[flat].reset_index(drop=True)

        def predict(model, xx, st=st):
            return model.predict(xx).reshape(-1, 50) * st

        base = predict(mv, xt)
        gap = np.nanmean(np.abs(mean_valid(base) - mean_valid(forecasts["tree_wv"])) / level) * 100
        fits[f"visits_{lead}"] = {"trees": int(mv.booster_.num_trees()), "gap_to_archive_pct": gap}
        known = np.isfinite(u_in) & np.isfinite(u_wk)
        cf = xt.copy()
        cf["visits_last_complete_day"] = np.repeat(np.log1p(np.where(known, u_in, seen)), 50)
        cf["visits_last_matching_weekday"] = np.repeat(
            np.where(known, np.log1p(u_wk), actt["visits_last_matching_weekday"].to_numpy()),
            50,
        )
        table["react_tree"] = np.where(
            known, mean_valid(base - predict(mv, cf)) / level * 100, np.nan
        )
        pd_rows = {}
        for mult in MULTIPLIERS:
            xx = xt.copy()
            xx["visits_last_complete_day"] = np.repeat(
                np.log1p(mult * np.where(np.isfinite(u_in), u_in, np.nan)), 50
            )
            pd_rows[mult] = mean_valid(predict(mv, xx))
        for mult in MULTIPLIERS:
            change = (pd_rows[mult] - pd_rows[1.0]) / level * 100
            table[f"pd_visits_{mult}"] = np.where(np.isfinite(u_in), change, np.nan)
        contrib = np.abs(mv.predict(xt.loc[vt.ravel()], pred_contrib=True)[:, :-1]).mean(0)
        share = pd.Series(contrib / contrib.sum() * 100, index=xt.columns)
        fits[f"visits_{lead}"]["shap_share_pct"] = float(share[VISIT_FIELDS].sum())
        fits[f"visits_{lead}"]["shap_top"] = share.sort_values(ascending=False).head(4).to_dict()

        # Tree-based model with traffic, fitted again.
        xr = x.assign(**{c: np.repeat(act[c].to_numpy(), 50) for c in ROAD_FIELDS})
        mr = fit_median(xr, y, scale, split, ok)
        xt = xr.loc[flat].reset_index(drop=True)
        base = predict(mr, xt)
        gap = np.nanmean(np.abs(mean_valid(base) - mean_valid(forecasts["tree_wr"])) / level) * 100
        road = np.expm1(actt["historical_road_flow"].to_numpy())
        for mult in MULTIPLIERS:
            xx = xt.copy()
            xx["historical_road_flow"] = np.repeat(np.log1p(mult * road), 50)
            change = (mean_valid(predict(mr, xx)) - mean_valid(base)) / level * 100
            table[f"pd_roads_{mult}"] = np.where(np.isfinite(road), change, np.nan)
        contrib = np.abs(mr.predict(xt.loc[vt.ravel()], pred_contrib=True)[:, :-1]).mean(0)
        share = pd.Series(contrib / contrib.sum() * 100, index=xt.columns)
        spread = pd.Series(road).groupby(tf.site.to_numpy())
        fits[f"roads_{lead}"] = {
            "trees": int(mr.booster_.num_trees()),
            "gap_to_archive_pct": gap,
            "shap_share_pct": float(share[ROAD_FIELDS].sum()),
            "rows_with_input": int(np.isfinite(road).sum()),
            "site_cv_median": float((spread.std() / spread.mean()).median()),
            "site_range_median_pct": float(((spread.max() / spread.min() - 1) * 100).median()),
        }
        rows.append(table)
        print(f"lead {lead}: fits {fits[f'visits_{lead}']} {fits[f'roads_{lead}']}")

    # All 2024 days, April to December: demand anomaly against the visit anomaly lags before.
    common = [c for c in daily.columns if c in visits.columns]
    vlog = np.log(visits[common] / usual_visits[common]).replace([np.inf, -np.inf], np.nan)
    dlog = np.log(daily[common] / usual_daily[common]).replace([np.inf, -np.inf], np.nan)
    panel = []
    for lag in (0, 2, 3):
        z = pd.DataFrame({"d": dlog.stack(), "v": vlog.shift(lag).stack()}).dropna()
        z = z.loc[pd.IndexSlice["2024-04-01":"2024-12-31", :], :].reset_index()
        z.columns = ["day", "site", "d", "v"]
        z["lag"] = lag
        panel.append(z)
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(CACHE / "rows.parquet")
    pd.concat(panel, ignore_index=True).to_parquet(CACHE / "daily_2024.parquet")
    (CACHE / "hourly.npz").unlink(missing_ok=True)
    (CACHE / "fits.json").write_text(json.dumps(fits, indent=2))


# ------------------------------------------------------------------------------------------
# Summaries (fast, from the cache)
# ------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------


def capped(x):
    return np.clip(np.asarray(x, float), -CAP, CAP)


def summarise():
    rows = pd.read_parquet(CACHE / "rows.parquet")
    daily = pd.read_parquet(CACHE / "daily_2024.parquet")
    fits = json.loads((CACHE / "fits.json").read_text())
    r = {"fits": fits}
    for lead in (1, 2):
        d = rows[rows.lead.eq(lead)]
        d = d[np.isfinite(d.ratio) & np.isfinite(d.level) & np.isfinite(d.err_tree_w)]
        d = d.reset_index(drop=True)
        boot = Sites(d.site)
        drop, low = (d.ratio <= DROP).to_numpy(), (d.ratio <= LOW).to_numpy()
        xmas = d.day.between(*CHRISTMAS).to_numpy()
        november = (d.day < "2024-12-01").to_numpy()
        r[f"n_{lead}"] = len(d)
        r[f"n_drop_{lead}"], r[f"n_low_{lead}"] = int(drop.sum()), int(low.sum())
        r[f"drop_sites_{lead}"] = int(d.site[drop].nunique())
        r[f"drop_xmas_{lead}"] = int((drop & xmas).sum())
        r[f"top_date_share_{lead}"] = float(d.day[drop].value_counts().iloc[0] / drop.sum())
        r[f"ratio_month_{lead}"] = d.groupby(d.day.dt.month).ratio.median().to_dict()
        r[f"ratio_hist_{lead}"] = {
            "nov": d.ratio[november].to_numpy().tolist(),
            "dec": d.ratio[~november].to_numpy().tolist(),
        }
        r[f"capped_share_{lead}"] = float((d.err_tree_w.abs() > CAP).mean() * 100)
        models = ["tree_w", "tree_wv"] + (
            [f"{f}_{s}" for f in FOUNDATION for s in ("weather", "visits")] if lead == 1 else []
        )
        # Reading minus forecast, capped, against the other sites on the same date.
        err = {m: demean(capped(d[f"err_{m}"]), d.day) for m in models}
        for m in models:
            r[f"extra_{m}_drop_{lead}"] = boot.gap(err[m], drop, ~drop)
            r[f"extra_{m}_low_{lead}"] = boot.gap(err[m], low, ~low)
        r[f"removed_drop_{lead}"] = boot.gap(err["tree_wv"] - err["tree_w"], drop, ~drop)
        r[f"extra_tree_w_noxmas_{lead}"] = boot.gap(err["tree_w"], drop & ~xmas, ~drop & ~xmas)
        r[f"extra_tree_w_raw_{lead}"] = boot.gap(demean(d.err_tree_w, d.day), drop, ~drop)
        r[f"extra_tree_w_twoway_{lead}"] = boot.gap(
            demean(capped(d.err_tree_w), d.day, d.site), drop, ~drop
        )
        # Reactions: change of the daily forecast from the visit inputs.
        react = {"tree": capped(d.react_tree)}
        if lead == 1:
            react.update({fam: capped(d[f"react_{fam}"]) for fam in FOUNDATION})
        for name, v in react.items():
            r[f"react_{name}_drop_{lead}"] = boot.mean(v, drop)
            r[f"react_{name}_low_{lead}"] = boot.mean(v, low)
        r[f"react_tree_dec_{lead}"] = boot.mean(react["tree"], ~november)
        r[f"react_tree_nov_{lead}"] = boot.mean(react["tree"], november)
        r[f"react_tree_drop_noxmas_{lead}"] = boot.mean(react["tree"], drop & ~xmas)
        # Needed and given change by bin of the visit input.
        bins = np.digitize(d.ratio, EDGES[1:-1], right=True)
        r[f"bins_{lead}"] = {
            "n": [int((bins == b).sum()) for b in range(len(BIN_LABELS))],
            "needed": [boot.mean(err["tree_w"], bins == b) for b in range(len(BIN_LABELS))],
            "given": [boot.mean(react["tree"], bins == b) for b in range(len(BIN_LABELS))],
        }
        # Partial dependence: forecast change against the input at 100% of usual.
        for kind in ("visits", "roads"):
            r[f"pd_{kind}_{lead}"] = [boot.mean(capped(d[f"pd_{kind}_{m}"])) for m in MULTIPLIERS]
    # All 2024 days, April to December: demand against the other sites on the same date.
    for lag in (0, 2, 3):
        z = daily[daily.lag.eq(lag)].reset_index(drop=True)
        boot = Sites(z.site)
        anomaly = demean(capped((np.exp(z.d) - 1) * 100), z.day)
        ratio = np.exp(z.v).to_numpy()
        drop = ratio <= DROP
        r[f"demand_drop_{lag}"] = boot.gap(anomaly, drop, ~drop)
        r[f"demand_drop_raw_{lag}"] = (np.exp(boot.gap(demean(z.d, z.day), drop, ~drop)) - 1) * 100
        r[f"elasticity_{lag}"] = boot.slope(demean(np.clip(z.v, -2, 2), z.day), anomaly)
        r[f"n_daily_drop_{lag}"] = int(drop.sum())
        r[f"n_daily_{lag}"] = len(z)
        bins = np.digitize(ratio, EDGES[1:-1], right=True)
        r[f"daily_bins_{lag}"] = {
            "n": [int((bins == b).sum()) for b in range(len(BIN_LABELS))],
            "demand": [boot.mean(anomaly, bins == b) for b in range(len(BIN_LABELS))],
        }
    z = daily[daily.lag.eq(0)].pivot(index="day", columns="site", values="v")
    r["persistence"] = {
        lag: float(pd.concat([z.stack(), z.shift(lag).stack()], axis=1).dropna().corr().iloc[0, 1])
        for lag in (1, 2, 3, 7)
    }
    return r


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------

NEED = style.CHARCOAL
GIVE = style.BLUE
MODEL_ROWS = [
    ("Tree-based model, 1 day", "tree", 1, style.BLUE, "o"),
    ("Tree-based model, 2 days", "tree", 2, style.BLUE, "s"),
    ("Chronos-2", "chronos2", 1, style.TEXT_ORANGE, "o"),
    ("Timestral", "timestral", 1, style.TEXT_TEAL, "o"),
    ("T0-gamma", "t0gamma", 1, style.PURPLE, "o"),
]


def heading(fig, x, text):
    fig.text(x, 0.973, text, va="top", weight="bold")


def interval(ax, x, est, lo, hi, colour, marker, horizontal=False, filled=True, size=2.8):
    face = colour if filled else "white"
    if horizontal:
        ax.plot([lo, hi], [x, x], color=colour, lw=0.8)
        ax.plot(est, x, marker=marker, ms=size, color=colour, mfc=face, mew=0.7, lw=0)
    else:
        ax.plot([x, x], [lo, hi], color=colour, lw=0.8)
        ax.plot(x, est, marker=marker, ms=size, color=colour, mfc=face, mew=0.7, lw=0)


def below(ax, handles, labels, x=0.5, ncol=2, **kw):
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(x, -0.25),
        ncol=ncol,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
        **kw,
    )


def model_axis(ax, n):
    ax.set_yticks(range(n)[::-1], [name for name, *_ in MODEL_ROWS[:n]], fontsize=5.8)
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.grid(axis="x")


def bin_axis(ax):
    ax.set_xticks(range(len(BIN_LABELS)), BIN_LABELS, fontsize=5.4)
    ax.set_xlim(-0.5, len(BIN_LABELS) - 0.5)
    ax.axhline(0, color=style.ASH, lw=0.6)
    ax.grid(axis="y")


def draw_reaction(r):
    """Frame 'Traffic and visits': the exceptional input days and the reaction of each model."""
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))

    # A. The visit input against its usual level, one day ahead.
    heading(fig, 0.008, "Past visits against the usual level")
    ax = fig.add_axes([0.06, 0.3, 0.25, 0.56])
    edges = np.exp(np.linspace(np.log(0.1), np.log(10), 41))
    hist = r["ratio_hist_1"]
    parts = [np.clip(hist[m], 0.101, 9.9) for m in ("nov", "dec")]
    ax.hist(parts, bins=edges, stacked=True, color=[style.MID_GREY, style.LIGHT_BLUE], lw=0)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 10], ["10", "25", "50", "100", "200", "400", "1000"])
    ax.minorticks_off()
    ax.set_xlim(0.1, 10)
    ax.axvline(DROP, color=style.TEXT_ORANGE, lw=0.8, ls=(0, (3, 2)))
    ax.text(
        DROP * 0.92,
        ax.get_ylim()[1] * 0.97,
        f"{r['n_drop_1']} site-days\nat 50% or less",
        ha="right",
        va="top",
        fontsize=5.6,
        color=style.TEXT_ORANGE,
    )
    ax.set_xlabel("Visits on the last complete day (% of usual)", labelpad=1.5)
    ax.set_ylabel("Site-days", labelpad=1.5)
    ax.grid(axis="y")
    below(
        ax,
        [Patch(color=style.MID_GREY), Patch(color=style.LIGHT_BLUE)],
        ["November 2024", "December 2024"],
    )

    # B. Change of the forecast from visits after a drop, by model.
    heading(fig, 0.375, "Reaction to visits at 50% or less")
    bx = fig.add_axes([0.475, 0.3, 0.19, 0.56])
    for i, (_, key, lead, colour, marker) in enumerate(MODEL_ROWS):
        interval(bx, len(MODEL_ROWS) - 1 - i, *r[f"react_{key}_drop_{lead}"], colour, marker, True)
    model_axis(bx, len(MODEL_ROWS))
    bx.set_xlim(-1.5, 2.0)
    bx.set_xlabel("Change of the forecast (% of usual import)", labelpad=1.5)

    # C. Partial dependence of the tree-based model on visits and traffic.
    heading(fig, 0.725, "Change when one input changes")
    cx = fig.add_axes([0.79, 0.3, 0.195, 0.56])
    xs = np.array(MULTIPLIERS) * 100
    cx.axhline(0, color=style.ASH, lw=0.6)
    for kind, colour in (("visits", style.BLUE), ("roads", style.TEXT_ORANGE)):
        for lead, ls in ((1, "-"), (2, (0, (3, 1.5)))):
            est = [v[0] for v in r[f"pd_{kind}_{lead}"]]
            cx.plot(xs, est, color=colour, lw=1.0, ls=ls, marker="o", ms=1.8)
    cx.set_xscale("log")
    cx.set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"])
    cx.minorticks_off()
    cx.set_ylim(-2, 2)
    cx.set_xlabel("Input (% of usual)", labelpad=1.5)
    cx.set_ylabel("% of usual import", labelpad=1.5)
    cx.grid(axis="y")
    cx.legend(
        [
            Line2D([], [], color=style.BLUE, lw=1.0),
            Line2D([], [], color=style.TEXT_ORANGE, lw=1.0),
            Line2D([], [], color=style.ASH, lw=1.0),
            Line2D([], [], color=style.ASH, lw=1.0, ls=(0, (3, 1.5))),
        ],
        ["Visits", "Traffic", "1 day", "2 days"],
        loc="upper center",
        bbox_to_anchor=(0.36, -0.25),
        ncol=4,
        fontsize=5.8,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.6,
    )
    fig.savefig(
        HERE / "figures/covariate_response.pdf",
        metadata={"Title": "Forecast reaction to past visits and traffic", "CreationDate": None},
    )
    plt.close(fig)


def draw_adequacy(r):
    """Frame 'Site visits': how demand moves after a drop, and the needed and given change."""
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))

    # A. All 2024 days: demand against other sites on the same date, by visits two days before.
    heading(fig, 0.008, "Demand by visits two days before, 2024")
    ax = fig.add_axes([0.065, 0.3, 0.255, 0.56])
    for i, v in enumerate(r["daily_bins_2"]["demand"]):
        interval(ax, i, *v, NEED, "D")
    bin_axis(ax)
    ax.set_xlabel("Visits two days before (% of usual)", labelpad=1.5)
    ax.set_ylabel("% of usual import", labelpad=1.5)

    # B. Test days, one day ahead: needed change against the change from visits.
    heading(fig, 0.385, "Needed and actual change, test days")
    bx = fig.add_axes([0.43, 0.3, 0.25, 0.56])
    b = r["bins_1"]
    for i in range(len(BIN_LABELS)):
        interval(bx, i - 0.14, *b["needed"][i], NEED, "D")
        interval(bx, i + 0.14, *b["given"][i], GIVE, "o")
    bin_axis(bx)
    bx.set_xlabel("Visits on the last complete day (% of usual)", labelpad=1.5)
    bx.set_ylabel("% of usual import", labelpad=1.5)
    below(
        bx,
        [
            Line2D([], [], color=NEED, marker="D", ms=2.8, lw=0.8),
            Line2D([], [], color=GIVE, marker="o", ms=2.8, lw=0.8),
        ],
        ["Needed (error without visits)", "Change from visits"],
    )

    # C. Error after a drop, by model, without and with visits.
    heading(fig, 0.745, "Error after visits at 50% or less")
    cx = fig.add_axes([0.835, 0.3, 0.155, 0.56])
    pairs = {
        "tree": ("tree_w", "tree_wv"),
        "chronos2": ("chronos2_weather", "chronos2_visits"),
        "timestral": ("timestral_weather", "timestral_visits"),
        "t0gamma": ("t0gamma_weather", "t0gamma_visits"),
    }
    for i, (_, key, lead, colour, _) in enumerate(MODEL_ROWS):
        without, with_ = pairs[key]
        yv = len(MODEL_ROWS) - 1 - i
        interval(cx, yv + 0.16, *r[f"extra_{without}_drop_{lead}"], colour, "o", True, False)
        interval(cx, yv - 0.16, *r[f"extra_{with_}_drop_{lead}"], colour, "o", True, True)
    model_axis(cx, len(MODEL_ROWS))
    cx.set_xlim(-4, 4)
    cx.set_xlabel("Reading minus forecast (%)", labelpad=1.5, loc="right")
    below(
        cx,
        [
            Line2D([], [], color=style.ASH, marker="o", mfc="white", ms=2.8, lw=0.8),
            Line2D([], [], color=style.ASH, marker="o", ms=2.8, lw=0.8),
        ],
        ["Without visits", "With visits"],
        x=0.3,
    )
    fig.savefig(
        HERE / "figures/covariate_response_error.pdf",
        metadata={
            "Title": "Demand and forecast error after a drop in visits",
            "CreationDate": None,
        },
    )
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Slide values
# ------------------------------------------------------------------------------------------


def triple(name, v, digits=1, sign=False):
    fmt = (lambda x: signed(x, digits)) if sign else (lambda x: f"{x:.{digits}f}")
    for suffix, x in zip(("", "Lo", "Hi"), v, strict=True):
        value(name + suffix, fmt(x))


def values(r):
    for lead, word in ((1, "One"), (2, "Two")):
        value(f"Rows{word}", f"{r[f'n_{lead}']:,}")
        value(f"DropRows{word}", f"{r[f'n_drop_{lead}']}")
        value(f"LowRows{word}", f"{r[f'n_low_{lead}']}")
        value(f"DropSites{word}", f"{r[f'drop_sites_{lead}']}")
        value(f"DropXmas{word}", f"{r[f'drop_xmas_{lead}']}")
        value(f"DropPct{word}", f"{r[f'n_drop_{lead}'] / r[f'n_{lead}'] * 100:.0f}")
        value(f"TopDatePct{word}", f"{r[f'top_date_share_{lead}'] * 100:.0f}")
        value(f"CappedPct{word}", f"{r[f'capped_share_{lead}']:.0f}")
        triple(f"ErrTree{word}", r[f"extra_tree_w_drop_{lead}"], sign=True)
        triple(f"ErrTreeVisits{word}", r[f"extra_tree_wv_drop_{lead}"], sign=True)
        triple(f"ErrTreeLow{word}", r[f"extra_tree_w_low_{lead}"], sign=True)
        triple(f"ErrNoXmas{word}", r[f"extra_tree_w_noxmas_{lead}"], sign=True)
        triple(f"ErrRaw{word}", r[f"extra_tree_w_raw_{lead}"], sign=True)
        triple(f"ErrTwoWay{word}", r[f"extra_tree_w_twoway_{lead}"], sign=True)
        triple(f"Removed{word}", r[f"removed_drop_{lead}"], sign=True)
        triple(f"ReactTree{word}", r[f"react_tree_drop_{lead}"], digits=2, sign=True)
        triple(f"ReactTreeLow{word}", r[f"react_tree_low_{lead}"], digits=2, sign=True)
        triple(f"ReactDec{word}", r[f"react_tree_dec_{lead}"], digits=2, sign=True)
        value(f"ShapVisits{word}", f"{r['fits'][f'visits_{lead}']['shap_share_pct']:.1f}")
        value(f"ShapRoads{word}", f"{r['fits'][f'roads_{lead}']['shap_share_pct']:.1f}")
        for kind, short in (("visits", "Visit"), ("roads", "Road")):
            for mult, label in ((0.5, "Half"), (2.0, "Double")):
                est = r[f"pd_{kind}_{lead}"][MULTIPLIERS.index(mult)]
                triple(f"{short}{label}{word}", est, digits=2, sign=True)
        value(f"DecRatio{word}", f"{r[f'ratio_month_{lead}'][12] * 100:.0f}")
    for fam, short in (("chronos2", "Chronos"), ("timestral", "Timestral"), ("t0gamma", "Tzero")):
        triple(f"React{short}", r[f"react_{fam}_drop_1"], digits=2, sign=True)
        triple(f"Err{short}", r[f"extra_{fam}_weather_drop_1"], sign=True)
        triple(f"Err{short}Visits", r[f"extra_{fam}_visits_drop_1"], sign=True)
    triple("Elasticity", r["elasticity_2"], digits=3)
    half = np.asarray(r["elasticity_2"]) * np.log(0.5)  # demand change when visits halve
    triple("HalfVisits", [half[0], half[1:].min(), half[1:].max()], digits=1, sign=True)
    triple("DemandDrop", r["demand_drop_2"], sign=True)
    est, lo, hi = r["demand_drop_2"]
    value("DemandDropAbs", f"{-est:.1f}")
    value("ReactTreeOneAbs", f"{abs(r['react_tree_drop_1'][0]):.2f}")
    value("ReactMax", f"{max(abs(r[f'react_{k}_drop_1'][0]) for k in ('tree', *FOUNDATION)):.1f}")
    triple("DemandDropRaw", r["demand_drop_raw_2"], sign=True)
    triple("DemandDropSame", r["demand_drop_0"], sign=True)
    value("DailyDrop", f"{r['n_daily_drop_2']:,}")
    value("Daily", f"{r['n_daily_2']:,}")
    value("Persistence", f"{r['persistence'][2]:.2f}")
    value("RoadCv", f"{r['fits']['roads_1']['site_cv_median'] * 100:.0f}")
    value("RoadRows", f"{r['fits']['roads_1']['rows_with_input']}")
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(VALUES.items()))
    (HERE / "covariate_response_values.tex").write_text(
        "% Written by figures_covariate_response.py from the 2024 study (31 sites).\n" + text
    )


def report(r):
    for key, v in r.items():
        if key.startswith(("ratio_hist", "bins", "daily_bins", "pd_")):
            continue
        print(f"{key}: {np.round(v, 3) if isinstance(v, np.ndarray) else v}")
    for lead in (1, 2):
        b = r[f"bins_{lead}"]
        for i, lab in enumerate(BIN_LABELS):
            print(lead, lab, b["n"][i], np.round(b["needed"][i], 2), np.round(b["given"][i], 2))
        for kind in ("visits", "roads"):
            print(lead, kind, [np.round(v, 2).tolist() for v in r[f"pd_{kind}_{lead}"]])
    for lag in (0, 2, 3):
        b = r[f"daily_bins_{lag}"]
        print(
            "daily lag",
            lag,
            [(n, np.round(v, 2).tolist()) for n, v in zip(b["n"], b["demand"], strict=True)],
        )


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if "--recompute" in sys.argv or not (CACHE / "rows.parquet").exists():
        compute()
    r = summarise()
    draw_reaction(r)
    draw_adequacy(r)
    values(r)
    report(r)


if __name__ == "__main__":
    main()
