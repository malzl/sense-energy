"""Normalised widths, coverage and accuracy on the original test slots."""

import json
import sys

import numpy as np
from common import LEADS
from score import Panel, crps13, test_cases
from study import CACHE, HERE, V2, cohorts, load_panel, readmodel, w, write


def score_new(p, cases):
    filled = np.zeros(len(cases), bool)
    fresh = np.full((len(cases), 48, 103), np.nan, dtype=np.float32)
    for k in ("clinical_slots", "partial0", "partial1"):
        with np.load(CACHE / f"{k}.npz") as f:
            i = f["ids"]
            assert not filled[i].any() and len(np.unique(i)) == len(i)
            if k == "clinical_slots":
                levels = f["levels"]
            else:
                np.testing.assert_array_equal(levels, f["levels"])
            fresh[i] = f["q"]
            filled[i] = True
    np.testing.assert_array_equal(filled, p.mask.any(1))
    take = np.searchsorted(levels, w.TAU)
    np.testing.assert_array_equal(levels[take], w.TAU)
    common = p.losses(fresh[..., take])
    native = common.copy()
    scores = []
    for i in range(0, len(p.y), 20000):
        sl = slice(i, i + 20000)
        q = fresh[p.case[sl], p.slotpos[sl]]
        assert (np.diff(q, axis=1) >= 0).all()
        scores.append(crps13(p.y[sl], q, levels))
    native["crps"] = np.concatenate(scores)
    return {"native13": common, "native103": native}


def collect(complete=True):
    rows = []
    comparisons = []
    a, roster = load_panel()
    groups = {"all": np.ones(len(roster), bool)}
    for k, take in cohorts(w.acute).items():
        groups[k] = np.isin(roster.j, w.acute[take])
    docs = json.loads((V2 / "trees_d01.json").read_text())
    details = []
    for arm in ["lgb_long", "lgb_long_temp", "lgb_meter", "lgb_calendar"]:
        for alpha, info in docs[arm]["quantiles"].items():
            details.append(
                dict(
                    model=arm,
                    quantile=alpha,
                    rounds=info["best_iteration"],
                    loss=info["validation_pinball_level_units"],
                    features=len(docs[arm]["features"]),
                    train=docs[arm]["train_rows"],
                    valid=docs[arm]["validation_rows"],
                )
            )
    write("tree_archive", details)
    for lead in LEADS:
        cases = test_cases(lead)
        p = Panel(cases, a, roster)
        assert np.array_equal(p.sites, np.arange(77))
        n = np.bincount(p.site)
        models = [
            "last_reading",
            "climatology",
            "weekly_persistence",
            "weekly_analogue",
            "sarima",
            "kde_holiday",
            "lgb_meter",
            "lgb_calendar",
            "lgb_long",
            "lgb_long_refit",
            "large_c32768_none",
            "large_c32768_flag",
        ]
        replay = {}
        if lead == 1:
            assert len(p.y) == 1199016
            np.testing.assert_array_equal(
                np.load(CACHE / "keys.npy"), cases[["j", "first", "last"]].to_numpy()
            )
            models += [
                "lgb_long_temp",
                "lgb_long_temp_refit",
                "lgb_long_tempclim_refit",
                "large_c32768_tempclim",
                "large_c32768_temp",
                "nn_calendar",
                "nn_weather",
            ]
            if complete:
                replay = score_new(p, cases)
                models.extend(["tree", *replay])
        crps = {}
        for model in models:
            data = replay[model] if model in replay else p.losses(readmodel(model, lead))
            crps[model] = data["crps"]
            by = {k: p.site_means(z) for k, z in data.items()}
            for group, take in groups.items():
                values = {
                    k: 100 * (by[k][take] / roster.scale_kwh.to_numpy()[take]).mean()
                    for k in ("crps", "ae", "bias", "wis", "width80")
                }
                rows.append(
                    dict(
                        lead=lead,
                        group=group,
                        model=model,
                        n=n[take].sum(),
                        sites=take.sum(),
                        **values,
                        coverage_site=100 * by["cover80"][take].mean(),
                        coverage_pooled=100 * np.average(by["cover80"][take], weights=n[take]),
                        width80_kwh=np.average(by["width80"][take], weights=n[take]),
                    )
                )
            print(lead, model, rows[-len(groups)]["crps"], flush=True)
        for k, ref in [
            ("large_c32768_none", "lgb_long_refit"),
            ("large_c32768_flag", "nn_calendar"),
            ("large_c32768_temp", "nn_weather"),
            ("large_c32768_temp", "tree"),
            ("large_c32768_temp", "lgb_long_temp_refit"),
            ("nn_weather", "nn_calendar"),
            ("native103", "nn_weather"),
            ("native103", "tree"),
            ("native103", "lgb_long_temp_refit"),
            ("native13", "large_c32768_temp"),
            ("native103", "native13"),
        ]:
            if k in crps and ref in crps:
                comparisons.append(
                    dict(lead=lead, model=k, reference=ref, **p.paired(crps[k], crps[ref]))
                )
    prefix = "" if complete else "private/"
    write(prefix + "half_hour", rows)
    write(prefix + "half_hour_pairs", comparisons)
    if complete:
        rounds = json.loads((HERE / "tree_fit.json").read_text())
        saved = docs["lgb_long_temp"]["quantiles"]
        delta = np.abs(readmodel("tree") - readmodel("lgb_long_temp"))
        print("tree verification", float(delta.max()), float(delta.mean()), flush=True)
        assert all(saved[q]["best_iteration"] == i for q, i in rounds.items())
        np.testing.assert_allclose(
            readmodel("tree"), readmodel("lgb_long_temp"), rtol=1e-6, atol=1e-6
        )


if __name__ == "__main__":
    collect("--check" not in sys.argv)
