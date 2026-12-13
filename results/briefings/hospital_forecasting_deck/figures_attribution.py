"""Which inputs do the models use? SHAP for the tree-based and LEAR models, occlusion for a
foundation model, on the main test panel.

Stages
------
``compute``  Refit the median model of three tree-based arms (meter only, with calendar, with
             calendar and temperature) at one day, and two arms at 14 days, with the benchmark's
             rows, settings and seed, and take TreeSHAP values (LightGBM ``pred_contrib``) on the
             scored test readings. Refit the LEAR model at a sample of origins (the origins of the
             occlusion run: three for each site) and take its exact linear SHAP values,
             coefficient x (input - window mean), in its scaled space. Check every refit against
             the archived forecasts.
``draw``     figures/attribution_models.pdf, figures/attribution_context.pdf and
             attribution_values.tex (macros \\Ax...).

The occlusion values of the foundation model come from
``code/scripts/hospital_forecast/chronos3_occlusion.py`` (Chronos-3 Base, 672 context steps, on
CPU, because no GPU was free for Chronos-3 Large).

Units. The tree-based models predict the reading divided by the site's mean of the last seven
days, so their SHAP values x 100 are % of that weekly mean. LEAR SHAP values are in its asinh-scaled
target. Occlusion is the mean absolute change of the median forecast, in % of the site's training
mean, when one block of the context is set to missing; it is not SHAP and its block values do not
add up to the forecast. Only the shares within one model are compared across models.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse  # noqa: E402
import sys  # noqa: E402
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

STUDY = ROOT / "results/experiments/hospital_forecast/main"
DATA = STUDY / "attribution"
THREADS = 2
WIDTH, HEIGHT = 145.6, 52.6
MED = 6
HOT, COLD = 18.0, 5.0  # issued daily mean temperature, as on the weather_days slide
EXAMPLE_HOUR = 12.0  # half-hour of the example day in the explainer (start time, local)
VALUES = {}

#: Common input groups of all models, in drawing order.
CATEGORIES = [
    ("issue", "Issue day to 16:30"),
    ("recent", "1 and 2 days before the issue day"),
    ("week", "Same weekday in past weeks"),
    ("older", "Other past days"),
    ("level", "Site size and lead"),
    ("calendar", "Calendar"),
    ("temperature", "Temperature"),
]
NAMES = dict(CATEGORIES)
COLOURS = {
    "issue": style.TEXT_ORANGE,
    "recent": "#F4A77F",
    "week": style.BLUE,
    "older": style.LIGHT_BLUE,
    "level": style.MID_GREY,
    "calendar": style.TEXT_TEAL,
    "temperature": style.PURPLE,
}
DARK = {"issue", "week", "calendar", "temperature"}  # white numbers on these colours
TREE_ARMS = [("load", 1), ("calendar", 1), ("weather", 1), ("load", 14), ("calendar", 14)]
TEMPERATURE = ("issued_temperature", "heating_degree", "cooling_degree")


def number(v, digits=0):
    text = f"{v:.{digits}f}"
    return "$-$" + text[1:] if text.startswith("-") else text


def value(name, v, digits=0):
    assert name.isalpha(), name
    VALUES["Ax" + name] = number(v, digits) if not isinstance(v, str) else v


def signed_value(name, v, digits=1):
    assert name.isalpha(), name
    VALUES["Ax" + name] = f"{v:+.{digits}f}".replace("-", "$-$")


# ------------------------------------------------------------------------------------------
# Compute: tree-based models
# ------------------------------------------------------------------------------------------


def tree_group(column):
    if column.startswith("available_lag_336"):
        return "week"
    if column.startswith("available_lag_48"):
        return "lag48"  # issue day or an earlier day, by the target half-hour (see below)
    if column in ("last_reading", "mean_last_6h", "mean_last_day"):
        return "issue"  # the last reading, 6-hour and 1-day means end at 16:30 on the issue day
    if column in ("log_weekly_level", "lead_halfhours"):
        return "level"
    if column.startswith(("clock", "weekday")) or column == "holiday":
        return "calendar"
    if column in TEMPERATURE:
        return "temperature"
    raise KeyError(column)


def tree_shap(stage, lead, keys, arrays, out, panel, test):
    import lightgbm as lgb
    from design import TZ, positions
    from horizon_baselines import SEED, TRAIN_LIMIT, features, manifest

    frame = manifest("main", keys, arrays, lead, out)
    x, base, scale, y, valid = features(frame, arrays)
    temp = None
    if stage == "weather":
        from horizon_weather import temperature

        temp = temperature(frame, arrays, lead)
        x["issued_temperature"] = temp.ravel()
        x["heating_degree"] = np.maximum(15.5 - temp, 0).ravel()
        x["cooling_degree"] = np.maximum(temp - 18.0, 0).ravel()
    if stage == "load":
        x = x[base]
    split = np.repeat(frame.split.to_numpy(), 50)
    ok = valid & np.isfinite(y)
    train = np.flatnonzero((split == "train") & ok)
    used = (
        np.sort(np.random.default_rng(SEED).choice(train, TRAIN_LIMIT, replace=False))
        if len(train) > TRAIN_LIMIT
        else train
    )
    val = (split == "validation") & ok
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.5,
        n_estimators=275,
        num_leaves=31,
        min_child_samples=60,
        max_bin=127,
        learning_rate=0.06,
        random_state=SEED,
        n_jobs=THREADS,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(
        x.iloc[used],
        y[used] / scale[used],
        eval_set=[(x.loc[val], y[val] / scale[val])],
        eval_metric="quantile",
        callbacks=[lgb.early_stopping(22, verbose=False)],
    )

    is_test = frame.split.eq("test").to_numpy()
    rows = frame.loc[is_test].reset_index(drop=True)
    np.testing.assert_array_equal(rows[["day", "site"]], test[["day", "site"]])
    mask = panel.mask
    pick = np.flatnonzero(np.repeat(is_test, 50))[mask.ravel()]
    xs = x.iloc[pick]
    contrib = model.booster_.predict(
        xs, pred_contrib=True, num_iteration=model.best_iteration_, num_threads=THREADS
    )
    pred = model.predict(xs)
    np.testing.assert_allclose(contrib.sum(axis=1), pred, rtol=1e-4, atol=1e-5)
    archived = np.asarray(
        np.load(STUDY / f"horizons/d{lead:02d}/lgb_q_{stage}.npy", mmap_mode="r")[..., MED]
    )[mask]
    gap = np.abs(np.maximum(pred * scale[pick], 0) - archived).mean() / archived.mean()

    # Which day does each same-half-hour lag come from? lag_48_i is (back + i) days before the
    # target, where back = ceil((t - last) / 48); the issue day is `lead` days before the target.
    t, _ = positions(rows)
    back = -(-(t - rows["last"].to_numpy()[:, None]) // 48)
    back = back[mask]
    shap = pd.DataFrame(contrib[:, :-1] * 100, columns=x.columns)  # % of the weekly mean
    absolute = {g: np.zeros(len(shap)) for g, _ in CATEGORIES}
    signed = {g: np.zeros(len(shap)) for g, _ in CATEGORIES}
    for c in x.columns:
        g = tree_group(c)
        v = shap[c].to_numpy()
        if g == "lag48":
            on_issue = (back + int(c.rsplit("_", 1)[1])) == lead
            for name, part in (("issue", on_issue), ("recent", ~on_issue)):
                absolute[name] += np.where(part, np.abs(v), 0)
                signed[name] += np.where(part, v, 0)
        else:
            absolute[g] += np.abs(v)
            signed[g] += v
    row = np.broadcast_to(np.arange(len(rows))[:, None], mask.shape)[mask]
    utc = pd.to_datetime(arrays["utc"][t[mask]], unit="ns", utc=True)
    local = pd.DatetimeIndex(utc).tz_convert(TZ)
    table = pd.DataFrame({g: absolute[g] for g, _ in CATEGORIES}).astype("float32")
    for g, _ in CATEGORIES:
        table["s_" + g] = signed[g].astype("float32")
    table["row"] = row
    table["j"] = rows.j.to_numpy()[row]
    table["hour"] = (local.hour + local.minute / 60).to_numpy()
    table["weekday"] = local.dayofweek.to_numpy()
    table["holiday"] = arrays["calendar"][t[mask], 4]
    table["base"] = contrib[:, -1] * 100
    table["pred"] = pred * 100
    table["actual"] = y[pick] / scale[pick] * 100
    if temp is not None:
        tt = np.where(valid.reshape(-1, 50)[is_test], temp[is_test], np.nan)
        with np.errstate(all="ignore"):
            table["daily_temperature"] = np.nanmean(tt, axis=1)[row]
    table.to_parquet(DATA / f"tree_{stage}_d{lead:02d}.parquet")
    by_input = pd.DataFrame({"mean_abs": shap.abs().mean(), "mean_signed": shap.mean()})
    by_input.to_csv(DATA / f"tree_{stage}_d{lead:02d}_inputs.csv")
    print(
        f"tree {stage} lead {lead}: {len(table)} readings, {len(used)} training rows, "
        f"best iteration {model.best_iteration_}, refit gap {100 * gap:.2f}%",
        flush=True,
    )
    return dict(
        stage=stage,
        lead=lead,
        readings=len(table),
        train_rows=len(used),
        best_iteration=model.best_iteration_,
        gap_percent=100 * gap,
    )


# ------------------------------------------------------------------------------------------
# Compute: LEAR
# ------------------------------------------------------------------------------------------


def lear_window(x, y, x0):
    """lear.fit_window without the reference checks, also returning the exact linear SHAP values.

    phi[h, i] = beta[h, i] * (z0[i] - mean[h, i]) in the asinh-scaled target of half-hour h, so
    zhat[h] = mean of the scaled target + sum over i of phi[h, i].
    """
    import lear

    med, scale = lear.robust(x[:, : lear.N_CONT])
    keep = np.flatnonzero(scale > 1e-9)
    dummies = x[:, lear.N_CONT :]
    keep_d = np.flatnonzero(dummies.std(axis=0) > 0)
    z = np.concatenate([np.arcsinh((x[:, keep] - med[keep]) / scale[keep]), dummies[:, keep_d]], 1)
    z0 = np.concatenate(
        [np.arcsinh((x0[keep] - med[keep]) / scale[keep]), x0[lear.N_CONT + keep_d]]
    )
    cols = np.concatenate([keep, lear.N_CONT + keep_d])
    pred = np.full(48, np.nan)
    phi = np.full((48, lear.N_INPUTS), np.nan)
    shared = None
    for h in range(48):
        ok = np.isfinite(y[:, h])
        if ok.sum() < lear.MIN_ROWS:
            continue
        ym, ys = lear.robust(y[ok, h : h + 1])
        ys = ys[0] if ys[0] > 1e-9 else 1.0
        zy = np.arcsinh((y[ok, h] - ym[0]) / ys)
        if ok.all():
            if shared is None:
                centred = z - z.mean(axis=0)
                shared = (z.mean(axis=0), centred, centred.T @ centred, lear.basis(centred))
            mean, zc, gram, span = shared
        else:
            mean = z[ok].mean(axis=0)
            zc = z[ok] - mean
            gram = zc.T @ zc
            span = None
        yc = zy - zy.mean()
        sigma2 = max(float(np.var(zy)), 1e-12)
        xy, yy = zc.T @ yc, float(yc @ yc)
        floor = 0.0 if span is None else max(yy - float(np.sum((span.T @ yc) ** 2)), 0.0) / sigma2
        beta, _, _ = lear.aic_path(gram, xy, yy, len(zy), sigma2, floor, lear.MARGIN)
        contribution = beta * (z0 - mean)
        pred[h] = ym[0] + ys * np.sinh(zy.mean() + contribution.sum())
        phi[h] = 0.0
        phi[h, cols] = contribution
    return pred, phi


def lear_shap(lead, arrays, sample):
    import lear

    m = lear.day_matrices(arrays)
    target = np.asarray((sample.day - m["day0"]).dt.days)
    j = sample.j.to_numpy()
    n = len(sample)
    phi = np.full((n, len(lear.WINDOWS), 48, lear.N_INPUTS), np.nan, dtype="float32")
    pred = np.full((n, len(lear.WINDOWS), 48), np.nan)
    archived = np.full_like(pred, np.nan)
    for site in np.unique(j):
        days, x, y = lear.examples(m, site, lead)
        idx = np.flatnonzero(j == site)
        x0 = lear.design(m, site, target[idx], lead)
        with np.load(STUDY / f"lear/fits/d{lead:02d}/site{site:03d}.npz") as f:
            pos = pd.Index(f["origins"]).get_indexer(target[idx])
            assert (pos >= 0).all()
            archived[idx] = f["points"][pos]
        for k, i in enumerate(idx):
            end = np.searchsorted(days, target[i] - lead - 1, side="right")
            for w, window in enumerate(lear.WINDOWS):
                begin = 0 if window == 0 else max(0, end - window)
                if end - begin < lear.MIN_ROWS:
                    continue
                pred[i, w], phi[i, w] = lear_window(x[begin:end], y[begin:end], x0[k])
    both = np.isfinite(pred) & np.isfinite(archived)
    assert (np.isfinite(pred) == np.isfinite(archived)).all()
    gap = np.max(np.abs(pred[both] - archived[both]) / np.maximum(np.abs(archived[both]), 1.0))
    np.savez_compressed(
        DATA / f"lear_shap_d{lead:02d}.npz",
        phi=phi,
        pred=pred,
        j=j,
        day=sample.day.to_numpy(),
        windows=np.array(lear.WINDOWS),
    )
    print(f"LEAR lead {lead}: {n} origins, largest gap to the archive {gap:.2e}", flush=True)
    return dict(stage="lear", lead=lead, origins=n, max_relative_gap=gap)


def occlusion_check(arrays, test):
    """Full-context median of the CPU run against the archived GPU forecast on the same rows."""
    with np.load(DATA / "occlusion_c3.npz") as f:
        rows, full = f["rows"], f["full"][..., MED]
        np.testing.assert_array_equal(test.j.to_numpy()[rows], f["j"])
        np.testing.assert_array_equal(test.day.to_numpy()[rows].astype("int64"), f["day"])
    archive = np.load(STUDY / "chronos3/d01/base_c672.npy", mmap_mode="r")
    gpu = np.asarray(archive[rows, :48, MED], dtype=float)
    gap = np.abs(full - gpu).mean() / np.abs(gpu).mean()
    print(f"occlusion full context vs archived Chronos-3 Base: gap {100 * gap:.2f}%", flush=True)
    return dict(stage="occlusion", lead=1, origins=len(rows), gap_percent=100 * gap)


def compute(parts):
    from design import load
    from engineered_scores import SitePanel

    DATA.mkdir(parents=True, exist_ok=True)
    out, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    checks = []
    if "occlusion" in parts:
        checks.append(occlusion_check(arrays, test))
    if "tree" in parts:
        panel = SitePanel(test, arrays)
        assert (len(panel.y), panel.ns, panel.dates) == (239703, 77, 69)
        for stage, lead in TREE_ARMS:
            checks.append(tree_shap(stage, lead, keys, arrays, out, panel, test))
    if "lear" in parts:
        with np.load(DATA / "occlusion_c3.npz") as f:
            sample = test.loc[f["rows"], ["day", "j"]].reset_index(drop=True)
        for lead in (1, 14):
            checks.append(lear_shap(lead, arrays, sample))
    path = DATA / "checks.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.DataFrame(checks)
    if len(old):
        old = old.loc[
            ~old.set_index(["stage", "lead"]).index.isin(new.set_index(["stage", "lead"]).index)
        ]
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)


# ------------------------------------------------------------------------------------------
# Draw
# ------------------------------------------------------------------------------------------


def mean_shares(parts):
    """Mean over forecasts of each group's share of the forecast's total |attribution| (%).

    parts: forecasts x groups, absolute values. Forecasts with no attribution (a LEAR model that
    selected no input) are left out. Unlike the share of the mean, the mean of the shares does not
    let one forecast decide: one LEAR forecast with an issue-day input far outside its window
    has a total of 2e12 in the scaled target (the benchmark caps that forecast at the window
    maximum).
    """
    parts = pd.DataFrame(parts)
    total = parts.sum(axis=1, skipna=False)
    keep = total > 0
    return parts.loc[keep].div(total[keep], axis=0).mean() * 100


def tree_table(stage, lead):
    return pd.read_parquet(DATA / f"tree_{stage}_d{lead:02d}.parquet")


def tree_shares(table):
    return mean_shares(table[[g for g, _ in CATEGORIES]])


LEAR_GROUPS = ["issue", "day1", "day2", "week", "calendar"]  # the order of lear.BLOCKS


def lear_shares(lead):
    import lear

    with np.load(DATA / f"lear_shap_d{lead:02d}.npz") as f:
        phi = np.abs(f["phi"].astype(float))
    b = np.stack([phi[..., lo:hi].sum(-1) for lo, hi in lear.BLOCKS.values()], axis=-1)
    per_window = pd.DataFrame(
        [mean_shares(b[:, w].reshape(-1, len(LEAR_GROUPS))) for w in range(b.shape[1])]
    )
    per_window.columns = LEAR_GROUPS
    per_window.index = [w or "all" for w in lear.WINDOWS]
    mean = per_window.mean()  # every window counts the same, as in the LEAR mean forecast
    mapped = pd.Series(
        {
            "issue": mean.issue,
            "recent": mean.day1 + mean.day2,
            "week": mean.week,
            "calendar": mean.calendar,
        }
    )
    return mapped, per_window


OCCLUDED = ["issue_day", "day_before", "two_days_before", "same_weekday", "older"]


def occlusion_shares():
    from design import load
    from verification_examples import training_meter

    _, _, arrays = load("main")
    _, train, _ = training_meter(arrays)
    means = np.nanmean(train, axis=0)
    with np.load(DATA / "occlusion_c3.npz") as f:
        full = f["full"][..., MED]
        scale = 100 / means[f["j"]][:, None]
        change = {k: (np.abs(f[k][..., MED] - full) * scale).ravel() for k in OCCLUDED}
        rows = f["rows"]
    s = mean_shares(pd.DataFrame(change))
    mapped = pd.Series(
        {
            "issue": s.issue_day,
            "recent": s.day_before + s.two_days_before,
            "week": s.same_weekday,
            "older": s.older,
        }
    )
    return mapped, {k: float(v.mean()) for k, v in change.items()}, rows


def new_figure():
    style.setup()
    return plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))


def heading(fig, x, text, y=0.975):
    fig.text(x, y, text, weight="bold", va="top", fontsize=6.9, color=style.CHARCOAL)


def hour_axis(ax):
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24], ["00", "06", "12", "18", "24"])
    ax.set_xlabel("Hour of the target day", labelpad=1.5)
    ax.grid(axis="y")


def models_figure(rows):
    """Stacked shares of the input groups, one bar for each model."""
    fig = new_figure()
    heading(
        fig, 0.005, "Mean share of each input group in the attribution of one median forecast (%)"
    )
    ax = fig.add_axes([0.335, 0.25, 0.575, 0.64])
    for k, (_label, s, _) in enumerate(rows):
        if s is None:
            continue
        left = 0.0
        for key, _ in CATEGORIES:
            v = float(s.get(key, 0.0))
            if v <= 0:
                continue
            ax.barh(k, v, left=left, color=COLOURS[key], height=0.66, lw=0)
            if v >= 5:
                ax.text(
                    left + v / 2,
                    k,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.6,
                    color="white" if key in DARK else style.CHARCOAL,
                )
            left += v
    labels = [r[0] for r in rows]
    ax.set_yticks(range(len(rows)), labels, fontsize=5.9)
    for tick, (_, s, _method) in zip(ax.get_yticklabels(), rows, strict=True):
        if s is None:
            tick.set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    for k, (_, s, method) in enumerate(rows):
        if s is not None:
            ax.text(101.5, k, method, ha="left", va="center", fontsize=5.4, color=style.ASH)
    handles = [Patch(color=COLOURS[k], lw=0) for k, _ in CATEGORIES]
    fig.legend(
        handles,
        [n for _, n in CATEGORIES],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.015),
        fontsize=5.6,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.0,
        labelspacing=0.3,
    )
    fig.savefig(
        HERE / "figures/attribution_models.pdf",
        metadata={"Title": "Input attribution of five models", "CreationDate": None},
    )
    plt.close(fig)


def by_hour(table, column, mask=None):
    t = table if mask is None else table.loc[mask]
    return t.groupby((t.hour * 2).round() / 2)[column].mean()


def context_figure(calendar, weather):
    fig = new_figure()
    # a: mean |SHAP| by target hour, tree-based model with calendar.
    heading(fig, 0.005, "a  Tree-based model with calendar,\n    mean |SHAP| by hour", y=0.985)
    a = fig.add_axes([0.06, 0.36, 0.25, 0.47])
    for key in ("issue", "recent", "week", "level", "calendar"):
        a.plot(*zip(*by_hour(calendar, key).items(), strict=True), color=COLOURS[key], lw=1.0)
    hour_axis(a)
    a.set_ylabel("% of the site's weekly mean", labelpad=1.5)
    a.set_ylim(bottom=0)
    a.legend(
        [
            Line2D([], [], color=COLOURS[k], lw=1.2)
            for k in ("issue", "recent", "week", "level", "calendar")
        ],
        ["Issue day", "1 and 2 days before", "Same weekday", "Site size and lead", "Calendar"],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.3),
        ncol=2,
        fontsize=5.3,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.8,
        labelspacing=0.2,
    )

    # b: signed calendar SHAP on working days, weekends and bank holidays.
    heading(fig, 0.36, "b  Calendar inputs,\n    signed SHAP by hour", y=0.985)
    b = fig.add_axes([0.40, 0.36, 0.24, 0.47])
    working = (calendar.weekday < 5) & (calendar.holiday == 0)
    groups = [
        ("Working days", working, style.BLUE),
        ("Weekends", calendar.weekday >= 5, style.TEXT_ORANGE),
        (
            "Bank holiday (one date)",
            (calendar.weekday < 5) & (calendar.holiday > 0),
            style.TEXT_TEAL,
        ),
    ]
    for _, mask, colour in groups:
        b.plot(
            *zip(*by_hour(calendar, "s_calendar", mask).items(), strict=True), color=colour, lw=1.0
        )
    b.axhline(0, color=style.ASH, lw=0.5)
    hour_axis(b)
    b.legend(
        [Line2D([], [], color=c, lw=1.2) for _, _, c in groups],
        [n for n, _, _ in groups],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.3),
        ncol=2,
        fontsize=5.3,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.8,
        labelspacing=0.2,
    )

    # c: signed temperature SHAP on cold, usual and hot days.
    heading(fig, 0.69, "c  Temperature inputs by daily mean,\n    signed SHAP by hour", y=0.985)
    c = fig.add_axes([0.745, 0.36, 0.245, 0.47])
    temp = weather.daily_temperature
    classes = [
        ("5 °C or less", temp <= COLD, style.BLUE),
        ("5 to 18 °C", (temp > COLD) & (temp < HOT), style.MID_GREY),
        ("18 °C or more", temp >= HOT, style.TEXT_ORANGE),
    ]
    for _, mask, colour in classes:
        c.plot(
            *zip(*by_hour(weather, "s_temperature", mask).items(), strict=True),
            color=colour,
            lw=1.0,
        )
    c.axhline(0, color=style.ASH, lw=0.5)
    hour_axis(c)
    c.legend(
        [Line2D([], [], color=col, lw=1.2) for _, _, col in classes],
        [n for n, _, _ in classes],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.3),
        ncol=2,
        fontsize=5.3,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.8,
        labelspacing=0.2,
    )
    fig.savefig(
        HERE / "figures/attribution_context.pdf",
        metadata={"Title": "SHAP by hour, day type and temperature", "CreationDate": None},
    )
    plt.close(fig)


def explain_figure(calendar, hour):
    """SHAP of the tree-based model with calendar on the deck's example site and day."""
    import figures_explain_benchmark as fx

    s = fx.Study()
    day = calendar.loc[calendar.row.eq(s.row.name)].sort_values("hour")
    assert len(day) == 48 and (day.j == s.j).all()
    one = day.loc[day.hour.eq(hour)].iloc[0]
    keys = ["issue", "recent", "week", "level", "calendar"]
    fig = new_figure()
    clock = f"{int(hour):02d}:{int(round(hour % 1 * 60)):02d}"
    heading(fig, 0.005, f"a  The half-hour from {clock}: average forecast plus SHAP values")
    a = fig.add_axes([0.19, 0.13, 0.3, 0.71])
    labels = [
        "Average forecast",
        "Issue day to 16:30",
        "1 and 2 days before",
        "Same weekday, past weeks",
        "Site size and lead",
        "Calendar",
        "Forecast",
    ]
    level = float(one.base)
    a.plot(level, 0, "o", color=style.CHARCOAL, ms=3.2)
    a.text(level + 0.6, 0, f"{level:.0f}", va="center", ha="left", fontsize=5.8)
    for k, key in enumerate(keys, start=1):
        v = float(one["s_" + key])
        a.barh(k, v, left=level, color=COLOURS[key], height=0.62, lw=0)
        a.plot([level, level], [k - 1.31, k + 0.31], color=style.ASH, lw=0.4)
        end_x = level + v
        a.text(max(level, end_x) + 0.6, k, fx.signed(v), va="center", ha="left", fontsize=5.8)
        level = end_x
    last = len(keys) + 1
    a.plot([level, level], [last - 1.31, last], color=style.ASH, lw=0.4)
    a.plot(level, last, "o", color=style.CHARCOAL, ms=3.2)
    a.text(level + 0.6, last, f"{level:.0f}", va="center", ha="left", fontsize=5.8)
    meter = float(one.actual)
    a.plot(meter, last, "D", color=style.TEXT_ORANGE, ms=2.8)
    a.text(
        meter - 0.6,
        last,
        f"Meter {meter:.0f}",
        va="center",
        ha="right",
        fontsize=5.6,
        color=style.TEXT_ORANGE,
    )
    a.set_yticks(range(last + 1), labels, fontsize=5.8)
    a.set_ylim(last + 0.6, -0.6)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlabel("% of the site's weekly mean", labelpad=1.5)
    a.grid(axis="x")
    path = np.cumsum([float(one.base), *[float(one["s_" + k]) for k in keys]])
    lo, hi = min(path.min(), meter), max(path.max(), meter)
    a.set_xlim(5 * np.floor((lo - 4) / 5), 5 * np.ceil((hi + 5) / 5))

    heading(fig, 0.56, "b  SHAP value of each input group, whole day")
    b = fig.add_axes([0.6, 0.2, 0.385, 0.64])
    for key in keys:
        b.plot(
            day.hour, day["s_" + key], color=COLOURS[key], lw=1.0, label=labels[keys.index(key) + 1]
        )
    b.legend(
        loc="upper right",
        ncol=1,
        fontsize=5.2,
        frameon=False,
        handlelength=1.1,
        labelspacing=0.2,
        borderaxespad=0.2,
    )
    b.axhline(0, color=style.ASH, lw=0.5)
    b.axvline(hour, color=style.STONE, lw=0.8, zorder=0)
    hour_axis(b)
    b.set_ylabel("SHAP (% of the weekly mean)", labelpad=1.5)
    fig.savefig(
        HERE / "figures/attribution_explain.pdf",
        metadata={"Title": "SHAP of one forecast", "CreationDate": None},
    )
    plt.close(fig)
    return one, day


def window_mean(table, column, mask, hours):
    t = table.loc[mask & table.hour.between(*hours)]
    return float(t[column].mean())


def write_values(rows, tables, one, occ_change, same, lear_windows):
    names = {
        "Tree-based model, meter only": "TreeLoad",
        "Tree-based model with calendar": "Tree",
        "Tree-based model with calendar, temperature": "TreeWx",
        "LEAR model": "Lear",
        "Chronos-3 Base foundation model": "Chronos",
    }
    lead = "One"
    for label, s, _ in rows:
        if s is None:
            lead = "One" if label.startswith("One") else "Fourteen"
            continue
        for key, word in (
            ("issue", "Issue"),
            ("recent", "Recent"),
            ("week", "Week"),
            ("older", "Older"),
            ("level", "Level"),
            ("calendar", "Calendar"),
            ("temperature", "Temp"),
        ):
            value(names[label] + word + lead, float(s.get(key, 0.0)))
        value(names[label] + "LastThree" + lead, float(s.get("issue", 0) + s.get("recent", 0)))
    value("TreeWeekSample", float(same["week"]))
    value("TreeIssueSample", float(same["issue"]))
    checks = pd.read_csv(DATA / "checks.csv").set_index(["stage", "lead"])
    trees = checks.loc[[(a, b) for a, b in TREE_ARMS], "gap_percent"]
    value("TreeGapMax", float(trees.max()), 2)
    value("ChronosGap", float(checks.loc[("occlusion", 1), "gap_percent"]), 2)
    value("LearGap", f"{checks.loc[('lear', 1), 'max_relative_gap']:.0e}".replace("e-0", "e-"))
    value("Origins", str(int(checks.loc[("occlusion", 1), "origins"])))
    value("Readings", f"{int(checks.loc[('calendar', 1), 'readings']):,}".replace(",", "{,}"))
    value("LearCalendarAll", float(lear_windows.loc["all", "calendar"]))
    value("LearCalendarShort", float(lear_windows.loc[56, "calendar"]))
    for k, v in occ_change.items():
        value("Occ" + "".join(w.title() for w in k.split("_")), v, 1)

    cal, wx = tables["calendar", 1], tables["weather", 1]
    working = (cal.weekday < 5) & (cal.holiday == 0)
    holiday = (cal.weekday < 5) & (cal.holiday > 0)
    weekend = cal.weekday >= 5
    day = (10, 15.5)  # half-hours that start from 10:00 to 15:30, so 10:00 to 16:00
    signed_value("CalWorkingDay", window_mean(cal, "s_calendar", working, day), 1)
    signed_value("CalWeekendDay", window_mean(cal, "s_calendar", weekend, day), 1)
    signed_value("CalHolidayDay", window_mean(cal, "s_calendar", holiday, day), 1)
    value("HolidayDays", str(cal.loc[holiday, "row"].nunique()))
    from design import load

    test = load("main")[1].query("split == 'test'").reset_index(drop=True)
    dates = test.loc[cal.loc[holiday, "row"].unique(), "day"].unique()
    assert len(dates) == 1, dates  # the panel holds one weekday bank holiday
    value("HolidayDate", f"{dates[0].day} {dates[0]:%B %Y}")
    # Mean error (forecast minus meter, points) on weekday bank holidays, 10:00 to 16:00.
    for stage, word in (("load", "Load"), ("calendar", "Calendar")):
        t = tables[stage, 1]
        m = (t.weekday < 5) & (t.holiday > 0) & t.hour.between(*day)
        signed_value("HolidayBias" + word, float((t.pred - t.actual)[m].mean()))
        value("HolidayForecast" + word, float(t.pred[m].mean()))
        value("HolidayMeter", float(t.actual[m].mean()))
        value("HolidaySites", str(t.j[m].nunique()))
    value("WeekDay", window_mean(cal, "week", cal.hour >= 0, day))
    value("WeekNight", window_mean(cal, "week", cal.hour >= 0, (0, 5.5)))
    t = wx.daily_temperature
    hot, cold = t >= HOT, t <= COLD
    signed_value("TempHotAfternoon", window_mean(wx, "s_temperature", hot, (14, 19.5)), 1)
    signed_value("TempHotNight", window_mean(wx, "s_temperature", hot, (0, 5.5)), 1)
    signed_value("TempColdDay", window_mean(wx, "s_temperature", cold, (0, 24)), 1)
    mild = (t > COLD) & (t < HOT)
    signed_value("TempMildDay", window_mean(wx, "s_temperature", mild, (0, 24)), 1)
    value("HotSiteDays", f"{wx.loc[hot, 'row'].nunique():,}".replace(",", "{,}"))
    value("ColdSiteDays", f"{wx.loc[cold, 'row'].nunique():,}".replace(",", "{,}"))
    value("ExBase", float(one.base))
    value("ExForecast", float(one.pred))
    value("ExMeter", float(one.actual))
    for key, word in (
        ("issue", "Issue"),
        ("recent", "Recent"),
        ("week", "Week"),
        ("level", "Level"),
        ("calendar", "Calendar"),
    ):
        value("Ex" + word, f"{float(one['s_' + key]):+.1f}".replace("-", "$-$"))
    lines = ["% Written by figures_attribution.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "attribution_values.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(VALUES)} values")


def draw():
    tables = {(s, lead): tree_table(s, lead) for s, lead in TREE_ARMS}
    tree = {k: tree_shares(t) for k, t in tables.items()}
    lear1, lear1_windows = lear_shares(1)
    lear14, lear14_windows = lear_shares(14)
    occ, occ_change, occ_rows = occlusion_shares()
    rows = [
        ("One day ahead", None, ""),
        ("Tree-based model, meter only", tree["load", 1], "SHAP"),
        ("Tree-based model with calendar", tree["calendar", 1], "SHAP"),
        ("Tree-based model with calendar, temperature", tree["weather", 1], "SHAP"),
        ("LEAR model", lear1, "SHAP"),
        ("Chronos-3 Base foundation model", occ, "Occlusion"),
        ("14 days ahead", None, ""),
        ("Tree-based model, meter only", tree["load", 14], "SHAP"),
        ("Tree-based model with calendar", tree["calendar", 14], "SHAP"),
        ("LEAR model", lear14, "SHAP"),
    ]
    models_figure(rows)
    context_figure(tables["calendar", 1], tables["weather", 1])
    one, day = explain_figure(tables["calendar", 1], EXAMPLE_HOUR)

    # Same 231 origins as the occlusion run, for the tree-based model with calendar.
    cal = tables["calendar", 1]
    same = tree_shares(cal.loc[cal.row.isin(occ_rows)])
    write_values(rows, tables, one, occ_change, same, lear1_windows)
    summary = pd.DataFrame(
        {r[0] + (" (14 d)" if k > 6 else ""): r[1] for k, r in enumerate(rows) if r[1] is not None}
    )
    summary["Tree calendar, occlusion origins"] = same
    print(summary.reindex([g for g, _ in CATEGORIES]).round(1).fillna(0).T.to_string())
    print("LEAR one day by window\n", lear1_windows.round(1).to_string())
    print("LEAR 14 days by window\n", lear14_windows.round(1).to_string())
    print({k: round(v, 2) for k, v in occ_change.items()})
    print(
        day[
            [
                "hour",
                "base",
                "pred",
                "actual",
                *("s_" + g for g in ("issue", "recent", "week", "level", "calendar")),
            ]
        ]
        .round(1)
        .to_string()
    )
    print("\n".join(f"{k} = {v}" for k, v in sorted(VALUES.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="draw", choices=["compute", "draw"])
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=["occlusion", "tree", "lear"],
        default=["occlusion", "tree", "lear"],
    )
    args = parser.parse_args()
    compute(args.parts) if args.stage == "compute" else draw()


if __name__ == "__main__":
    main()
