"""Read-only checks on v2 H3 and H5. Run with the Chronos 3.0.0 interpreter, no model weights."""

# ruff: noqa: E402
import hashlib
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code/scripts/hospital_forecast_v2"))

import common as c
import event_scores as es
import numpy as np
import pandas as pd
import steering as s
import torch
from chronos.chronos3.layers import InstanceNorm
from chronos.chronos3.text._position_rows import position_row


def report(label, cases, values):
    z = cases[["day", "period"]].copy()
    z["delta"] = np.asarray(values)
    z = z.dropna()
    daily = z.groupby("day").delta.mean()
    print(
        label,
        "cases",
        len(z),
        "dates",
        len(daily),
        "better",
        int((daily < 0).sum()),
        "mean",
        round(daily.mean(), 6),
    )


def normalization():
    norm = InstanceNorm(use_arcsinh=True)
    for count in (0, 33, 48):
        past = torch.zeros((1, 672))
        past[:, :count] = 1
        future = torch.ones((1, 1))
        for amplitude in (1, 0.0001):
            _, params = norm(amplitude * past)
            scaled, _ = norm(amplitude * future, params)
            print("flag slots", count, "amplitude", amplitude, "future", round(scaled.item(), 7))
        _, params = norm(past, skip=torch.tensor([True]))
        assert norm(future, params)[0].item() == 1


def exposure(a, ev, roster, losses):
    h = ev[ev.group == "holiday"].copy()
    h = h[h.observed > 0]
    starts = np.argmax(np.isfinite(a["y"]), axis=0)
    pre = np.r_[0, np.cumsum(a["holiday"])]
    h["short"] = h.history < 32768
    h["late"] = h.short & (starts[h.j] > 0)
    h["zero"] = pre[h["last"] + 1] == pre[np.maximum(h["last"] - 32767, starts[h.j])]
    h["post_cutoff"] = h.day.gt("2025-01-15")
    print(
        h.groupby(["split", "post_cutoff"]).agg(
            n=("j", "size"),
            dates=("day", "nunique"),
            short=("short", "sum"),
            late=("late", "sum"),
            no_flag=("zero", "sum"),
        )
    )
    for ctx, mask in [(672, False), (8192, False), (32768, False), (32768, True)]:
        lo = np.maximum(h["last"] - (671 if mask else ctx - 1), starts[h.j])
        counts = pre[h["last"] + 1] - pre[lo]
        name = f"large_c{ctx}_flag" + ("14" if mask else "")

        def loss(arm):
            return es.case_losses(es.forecasts(arm), ev, a, roster).wis.loc[h.index]

        diff = loss(name) - loss(f"large_c{ctx}_none")
        for key, keep in [
            ("zero", counts == 0),
            ("partial", (counts > 0) & (counts < 48)),
            ("any", counts > 0),
            ("48", counts == 48),
        ]:
            if keep.any():
                report(name + "/" + key, h[keep], diff[keep])
        if mask:
            z = loss(name) - losses["B"].wis.loc[h.index]
            print(
                "masked minus B by date, sign counts",
                np.sign(z.groupby(h.day).mean()).value_counts(),
            )
            older = pre[lo] - pre[np.maximum(h["last"] - 32767, starts[h.j])]
            print("same input", int((older == 0).sum()))
            np.testing.assert_array_equal(z[older == 0], 0)


def prior_and_placebo(a, ev, qb, losses):
    H = s.holiday_residuals(a, ev, qb)
    grid = s.prior_grid(a, ev, qb)
    t = s.prior_tables(a, ev, grid)
    h, p = t["holiday"], t["placebo"]
    prior = pd.read_parquet(s.STEER / "prior.parquet")
    np.testing.assert_allclose(h.shift_kwh, prior.shift_kwh)
    np.testing.assert_array_equal(h.applied, prior.applied)
    np.testing.assert_array_equal(s.arm_C(qb, h).astype("float32"), es.forecasts("steer_C"))
    print(
        "holiday applied",
        h.applied.sum(),
        "own n<3",
        (h.applied & h.n_s.lt(3)).sum(),
        "own n=0",
        (h.applied & h.n_s.eq(0)).sum(),
    )
    asof = pd.DataFrame([s.prior_at(H, z.j, z.day, z.last) for z in p.itertuples()])
    future = p.m > asof.m
    np.testing.assert_array_equal(future, (p.shift_ratio - asof.shift_ratio).abs() > 1e-12)
    print(
        "F dates with future info",
        p.day[future].nunique(),
        "cases",
        future.sum(),
        "applied",
        (future & p.applied).sum(),
        "gate changes",
        (asof.applied != p.applied).sum(),
    )
    clean = p[p.applied & ~future]
    diff = (losses["F"].wis - losses["B"].wis).loc[clean.row].to_numpy()
    print("F unaffected dates", es.estimate(diff, clean))
    return h, p, grid


def diagnostics(a, ev, roster, h, p, grid, qb, losses):
    inp = s.Inputs(a, grid)
    notes = pd.read_csv(s.STEER / "statements.csv").set_index("row")
    applied = pd.concat([h[h.applied], p[p.applied]])
    assert set(applied.row) == set(notes.index)
    no_prior = []
    for case in applied.itertuples():
        i = case.row
        lo, history = inp.window(case.j, case.last)
        steps = s.band_steps(inp.wall, case.first, case.last)
        statement, R, _ = s.make_statement(case.shift_kwh, history, steps)
        saved = notes.loc[i]
        assert saved.sentence == statement.sentence
        assert hashlib.sha256(saved.sentence.encode()).hexdigest() == saved.sha256
        assert np.isclose(R, saved.R)
        z = position_row(statement, context_length=len(history), prediction_length=63)
        np.testing.assert_array_equal(np.flatnonzero(z) - len(history), np.arange(31, 51))
        if case.day == case.anchor:
            past, _ = inp.event_covariates(case.j, case.day, lo, case.last, 63, case.shift_ratio)
            no_prior.append(not past["event_window"].any())
    notes = notes[notes.group == "holiday"]
    val = notes.sentence.map(lambda x: float(re.search(r"height about (\S+) of", x).group(1)))
    err = np.abs(val / notes.R - 1)
    print(
        "holiday R",
        len(notes),
        notes.R.median(),
        "below .01",
        (notes.R < 0.01).sum(),
        "below .005",
        (notes.R < 0.005).sum(),
        "relative errors median",
        err.median(),
        "over 20pct",
        (err > 0.20).sum(),
    )
    k = h[h.applied].copy()
    k["empty"] = no_prior
    for keep in (k["empty"], ~k["empty"], k.day > k.day.min()):
        g = k[keep]
        report("D-B", g, (losses["D"].wis - losses["B"].wis).loc[g.row])
    for arm in ("C", "D", "E"):
        report(arm + "-B applied", k, (losses[arm].wis - losses["B"].wis).loc[k.row])
        report(arm + "-B all", h, (losses[arm].wis - losses["B"].wis).loc[h.row])
    replay = (losses["Breplay"].wis - losses["B"].wis).loc[k.row]
    for full in (False, True):
        m = ev.history.loc[k.row].ge(32768).to_numpy() == full
        report("Breplay-B full=" + str(full), k[m], replay[m])
    qe = es.forecasts("steer_E")
    for band in (True, False):
        panel = dict(a)
        panel["y"] = np.where((np.isin(a["slot"], s.BAND) == band)[:, None], a["y"], np.nan)

        def band_loss(q, panel=panel):
            return es.case_losses(q, ev, panel, roster).wis.loc[k.row]

        ref = band_loss(qb)
        report("E-B inside=" + str(band), k, band_loss(qe) - ref)
    med_shift = (qe[k.row][:, s.BAND, c.MEDIAN] - qb[k.row][:, s.BAND, c.MEDIAN]).mean(axis=1)
    print(
        "fraction moves as requested",
        (med_shift * k.shift_kwh > 0).mean(),
        "positive shifts",
        k.shift_kwh.gt(0).sum(),
    )
    print(
        "replay pointwise mean absolute diff",
        np.abs(es.forecasts("steer_Breplay")[k.row] - qb[k.row]).mean(),
    )


def shrinkage(a, ev, roster, h, qb):
    """Prequential quantile averages, outer evaluation on whole holiday periods."""
    k = ev.loc[h.row[h.applied]].reset_index(drop=True)
    ref = qb[h.row[h.applied]].astype(float)
    weights = np.arange(5) / 4
    for name in ("C", "E"):
        alt = es.forecasts("steer_" + name)[h.row[h.applied]].astype(float)
        curves = []
        for alpha in weights:
            q = ref + alpha * (alt - ref)
            w = es.case_losses(q, k, a, roster)
            curves.append(w.wis.groupby(k.day).mean())
        daily = pd.concat(curves, axis=1, keys=weights)
        periods = k.groupby("day").period.first()
        choices, diffs = [], []
        for day in daily.index:
            old = (daily.index < day - pd.Timedelta(days=1)) & (periods != periods[day])
            pick = daily.loc[old].mean().idxmin() if periods[old].nunique() >= 3 else 0
            choices.append(pick)
            diffs.append(daily.loc[day, pick] - daily.loc[day, 0.0])
        case = pd.DataFrame({"day": daily.index, "period": periods.to_numpy()})
        print(
            "shrink",
            name,
            "weights",
            np.unique(choices, return_counts=True),
            es.estimate(diffs, case),
        )


if __name__ == "__main__":
    normalization()
    a, roster = c.load_panel()
    ev = es.events()
    qb = es.forecasts(s.ARM_B)
    losses = {
        name: es.case_losses(es.forecasts("steer_" + name), ev, a, roster)
        for name in ("Breplay", "C", "D", "E", "F")
    }
    losses["B"] = es.case_losses(qb, ev, a, roster)
    exposure(a, ev, roster, losses)
    h, p, grid = prior_and_placebo(a, ev, qb, losses)
    diagnostics(a, ev, roster, h, p, grid, qb, losses)
    shrinkage(a, ev, roster, h, qb)
