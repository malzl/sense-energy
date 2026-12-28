"""Paired day-one ablation of the three clinical site classes in static LightGBM.

Run with the project environment and a private scratch directory outside the
repository. Fit the augmented model at the exact v2 validation-selected rounds.
Read the 37-feature baseline from the v2 forecast archive without modifying it.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
import trees  # noqa: E402
from common import OUT, load_cases, load_panel  # noqa: E402

DEST = OUT.parent / "clinical_review/profiles/type_lgb"
BASE = "lgb_long_temp"
EXTRA = ["class_acute", "class_other_inpatient", "class_other_clinical"]
FEATURES = trees.WITH_TEMP + EXTRA
THREADS = (2, 3, 3, 6, 3, 2, 1)
assert sum(THREADS) <= 20
LOG = json.loads((OUT / "trees_d01.json").read_text())
assert LOG[BASE]["features"] == trees.WITH_TEMP and len(trees.WITH_TEMP) == 37
np.testing.assert_equal(LOG["setup"]["quantiles"], trees.QUANTILES)
PARAMS = LOG["setup"]["params"]
assert {**trees.PARAMS, "num_threads": PARAMS["num_threads"]} == PARAMS


def classes(roster):
    assert roster.j.tolist() == list(range(77))
    result = np.where(roster.acute, 0, np.where(roster.inpatient, 1, 2))
    np.testing.assert_array_equal(np.bincount(result), [11, 26, 40])
    return result


def prepare(work):
    start = time.monotonic()
    a, roster = load_panel()
    case = load_cases(1)
    take = np.flatnonzero(case.eligible & case.split.isin(["train", "validation", "test"]))
    c = case.iloc[take].reset_index(drop=True)
    assert len(c) == LOG["setup"]["cases_eligible"]
    np.testing.assert_array_equal(roster.site.to_numpy()[c.j], c.site)
    x, level, y = trees.Features(a, 1).build(c)
    temp = trees.temperature_features(case, take, c, "issued", 1)
    onehot = np.eye(3, dtype="float32")[classes(roster)[c.j]]
    design = np.column_stack((x, temp, np.repeat(onehot, 48, axis=0)))
    assert design.shape == (len(c) * 48, len(FEATURES))
    print("Design", design.shape, "built in", round(time.monotonic() - start, 1), "s", flush=True)
    for split in ("train", "validation", "test"):
        select = c.split.eq(split).to_numpy()
        if split != "test":
            select &= c.usable.to_numpy()
        use = np.repeat(select, 48)
        if split != "test":
            use &= np.isfinite(y)
            np.save(work / f"y_{split}.npy", y[use])
        else:
            np.save(work / "level.npy", level[select])
            np.save(work / "keys.npy", c.loc[select, ["first", "last", "j"]].to_numpy())
        assert use.sum() == LOG[BASE][f"{split}_rows"]
        np.save(work / f"x_{split}.npy", np.ascontiguousarray(design[use]))


def worker(work, k):
    threads = THREADS[k]
    alpha = float(trees.QUANTILES[k])
    rounds = LOG[BASE]["quantiles"][f"{alpha:g}"]["best_iteration"]
    params = {**PARAMS, "num_threads": threads, "alpha": alpha}
    started = time.monotonic()

    def array(name):
        return np.load(work / f"{name}.npy", mmap_mode="r")

    train = lgb.Dataset(array("x_train"), label=array("y_train"), feature_name=FEATURES)
    val = lgb.Dataset(array("x_validation"), label=array("y_validation"), reference=train)
    print("Fitting", alpha, "rounds", rounds, "threads", threads, flush=True)

    def report(env):
        i = env.iteration + 1
        if i in (50, 200) or i % 500 == 0:
            elapsed = time.monotonic() - started
            print(
                f"q{alpha:g} {i}/{rounds} {elapsed:.1f}s, extrapolated fit {elapsed * rounds / i:.0f}s",
                flush=True,
            )

    fit = lgb.train(
        params,
        train,
        num_boost_round=rounds,
        valid_sets=[val],
        valid_names=["validation"],
        callbacks=[report],
    )
    assert fit.current_iteration() == rounds
    fitted = time.monotonic() - started
    pred = fit.predict(array("x_test"), num_threads=threads)
    assert len(pred) == LOG[BASE]["test_rows"] and np.isfinite(pred).all()
    gain = fit.feature_importance(importance_type="gain")
    meta = dict(
        alpha=alpha,
        threads=threads,
        rounds=rounds,
        validation_pinball=fit.best_score["validation"]["quantile"],
        fit_seconds=round(fitted, 1),
        total_seconds=round(time.monotonic() - started, 1),
        gain=dict(zip(FEATURES, gain.tolist(), strict=True)),
    )
    np.save(work / f"pred_{k}.npy", pred)
    (work / f"fit_{k}.json").write_text(json.dumps(meta, indent=2))
    print("Finished", alpha, meta["total_seconds"], "seconds", flush=True)


def run(work):
    prepare(work)
    jobs = [
        subprocess.Popen([sys.executable, __file__, "worker", str(work), "--index", str(k)])
        for k in range(len(THREADS))
    ]
    codes = [job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f"Worker return codes {codes}")


def replay(work):
    """Rebuild the archived upper quantile on identical 37-column data."""
    alpha = 0.95
    log = LOG[BASE]["quantiles"][f"{alpha:g}"]
    threads = 2

    def baseline(split):
        x = np.load(work / f"x_{split}.npy", mmap_mode="r")
        return np.asfortranarray(x[:, : len(trees.WITH_TEMP)])

    train = lgb.Dataset(
        baseline("train"), label=np.load(work / "y_train.npy"), feature_name=trees.WITH_TEMP
    )
    valid = lgb.Dataset(
        baseline("validation"), label=np.load(work / "y_validation.npy"), reference=train
    )
    model = lgb.train(
        {**PARAMS, "num_threads": threads, "alpha": alpha},
        train,
        num_boost_round=log["best_iteration"],
        valid_sets=[valid],
        valid_names=["validation"],
    )
    val = model.best_score["validation"]["quantile"]
    np.testing.assert_allclose(val, log["validation_pinball_level_units"], rtol=1e-10)
    gain = model.feature_importance(importance_type="gain")
    saved = np.array([log["gain"][k] for k in trees.WITH_TEMP])
    np.testing.assert_allclose(gain, saved, rtol=1e-10, atol=1e-8)
    # The archive sorts all seven forecasts. A raw upper quantile cannot
    # exceed that maximum, and is equal to it where no other quantile crosses.
    test = model.predict(baseline("test"), num_threads=threads)
    raw = np.maximum(test.reshape(-1, 48) * np.load(work / "level.npy")[:, None], 0).astype(
        "float32"
    )
    archived = np.load(OUT / "forecasts/d01" / f"{BASE}.npy")[:, :, -1]
    assert (raw <= archived).all()
    result = dict(
        quantile=alpha,
        rounds=model.current_iteration(),
        threads=threads,
        archived_validation_pinball=log["validation_pinball_level_units"],
        replay_validation_pinball=val,
        largest_split_gain_difference=float(abs(gain - saved).max()),
        test_slots=int(raw.size),
        matches_sorted_max=int((raw == archived).sum()),
        below_sorted_max=int((raw < archived).sum()),
    )
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "baseline_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["fit", "worker", "score", "replay"])
    cli.add_argument("work", type=Path)
    cli.add_argument("--index", type=int)
    opt = cli.parse_args()
    if opt.work.resolve().is_relative_to(ROOT):
        raise ValueError("Scratch location must stay outside the repository")
    opt.work.mkdir(exist_ok=True, parents=True, mode=0o700)
    if opt.stage == "fit":
        run(opt.work)
    elif opt.stage == "replay":
        replay(opt.work)
    elif opt.stage == "worker":
        worker(opt.work, opt.index)
    else:
        from type_lgb_scores import score

        score(opt.work)
