"""Refit the existing protected probabilities only on 2013 data for the first 64 meters.

The same fitted probabilities score both test cohorts. The neural alternative has
one fit per seed and objective. It sees 2014 features only for forward prediction.
"""

import os
import sys
import time
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ["RUN_CACHE"])
sys.path.insert(0, str(HERE.parent / "preserved"))
import repair as method  # noqa: E402
from repair import KEY, KEYS, NAMES, np, pd  # noqa: E402

LABELS = {
    "direct": "ramp_fit",
    "fixed": "joint_fit",
    "nested": "ramp_network",
    "separate": "joint_network",
}
METRICS = KEYS + NAMES + ("variogram",)
NAMES_WEEKLY = {"peak_2h": "peak_14h", "ramp_2h": "ramp_14h"}
PANELS = ("original", "additional")
SEEDS = (413, 103, 1709)
CAPS = {"20": 0.20, "05": 0.05, "00": 0.0}


def read(cohort, part="test", limit=None):
    assert cohort in PANELS and (part == "test" or (part == "fit" and cohort == "original"))
    with np.load(CACHE / f"{cohort}_{part}.npz") as src:
        m = pd.DataFrame({k: src[k][:limit] for k in ("j", "cluster", "day", "week", "b")})
        h, y = src["h"][:limit], src["y"][:limit]
    assert h.shape == (len(m), 28, 168) and y.shape == (len(m), 168)
    assert (m.week == 0).all() and (m.j == m.cluster).all()
    assert not m.duplicated(["j", "day"]).any()
    assert np.isfinite(y).all() and np.isfinite(h).all()
    return m, h, y


def fit(train, testing):
    # The forecast-only features for all test origins can be passed together
    # because method.network fits and standardises using the training rows only.
    m0, q, x = train
    r = method.mass(m0)
    scale = np.einsum("i,ihjk->hjk", r, q)[:, 0, 0]
    assert np.min(scale) > 0.0
    z = q / scale[None, :, None, None]
    features = np.concatenate([panel[2] for panel in testing])
    n = len(features)
    weights = {
        name: np.tile(np.eye(len(KEY))[i], (n, 1)) for i, name in enumerate(("history", *KEY[1:]))
    }
    for static, dynamic, target in [
        ("direct", "nested", z[:, 2]),
        ("fixed", "separate", z[:, 1:].mean(1)),
    ]:
        G = np.einsum("i,ijk->jk", r, target)
        w = method.solve(G)
        # The fitted combination cannot be worse on its fitting criterion
        # than any individual candidate distribution, including history.
        assert w @ G @ w <= np.diag(G).min() + 1e-8
        weights[static] = np.tile(w, (n, 1))
        weights[dynamic] = np.mean(
            [method.network(x, features, target, r, seed) for seed in SEEDS], axis=0
        )
    for w in weights.values():
        np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-10, rtol=0.0)
        assert np.min(w) >= -1.0e-12
    return weights, scale


def report(panel, weights, scale, c, cohort):
    m, R, _, (changes, locks) = panel
    w1 = method.mass(m)
    scores = {}
    logs = []
    task = f"portugal_weekly_{cohort}"
    for name, w in weights.items():
        v = np.einsum("ij,ihjk,ik->ih", w, R, w)
        np.testing.assert_allclose(v[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
        v[:, 0] = R[:, 0, 0, 0]
        scores[name] = {metric: 100 * v[:, j] for j, metric in enumerate(METRICS)}
        scores[name]["scaled_mean"] = (v[:, :3] / scale[None, :]).mean(1)
        logs.append(
            dict(
                task=task,
                source="chronos",
                power=c,
                method=LABELS.get(name, name),
                protected=w1 @ locks,
                changed=w1 @ (changes * w).sum(1),
                **dict(zip(KEY, w1 @ w, strict=True)),
            )
        )
    tab = method.comparisons(task, m, scores, 14).replace(
        {"method": LABELS, "ref": LABELS, "metric": NAMES_WEEKLY}
    )
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    tab["power"], tab["source"] = c, "chronos"
    return tab, pd.DataFrame(logs), scores


def build(cohort, part, c, limit=None):
    before = time.monotonic()
    data = read(cohort, part, limit)
    print(cohort, part, c, len(data[0]), "cases", flush=True)
    q, x, detail = method.build(data, c, part == "fit")
    print(cohort, part, c, "matrices complete", round(time.monotonic() - before, 1), flush=True)
    if part == "fit":
        assert cohort == "original"
        return data[0], q, x
    return data[0], q, x, detail


def compare_reference(c=0.2):
    # Independent interface check on three complete meters. The same calls as
    # in the preserved script must yield the original scores and probabilities.
    cohort = "original"
    tr = read(cohort, "fit", 147)
    te = read(cohort, "test", 147)
    ref, original = method.fit("portugal_weekly_original", "chronos", c, tr, te)
    train = build(cohort, "fit", c, 147)
    test = build(cohort, "test", c, 147)
    w, scale = fit(train, [test])
    tab, logs, _ = report(test, w, scale, c, cohort)
    keys = ["method", "ref", "metric"]
    pd.testing.assert_frame_equal(
        ref.sort_values(keys).reset_index(drop=True),
        tab.sort_values(keys).reset_index(drop=True),
        check_exact=False,
        atol=1e-11,
        rtol=1e-11,
    )
    pd.testing.assert_frame_equal(
        original.sort_values("method").reset_index(drop=True),
        logs.sort_values("method").reset_index(drop=True),
        check_exact=False,
        atol=1e-11,
        rtol=1e-11,
    )
    print("Scores and weights match the independent call to repair.fit.", flush=True)


def run(tag):
    c = CAPS[tag]
    training = build("original", "fit", c)
    assert training[0].j.nunique() == 64 and len(training[0]) == 3136
    panels = [build(s, "test", c) for s in PANELS]
    assert all(training[0].day.max() + 7 <= test[0].day.min() for test in panels)
    combined, scale = fit(training, panels)
    offset = 0
    tables = []
    coeff = []
    for cohort, test in zip(PANELS, panels, strict=True):
        cutoff = offset + len(test[0])
        weights = {name: w[offset:cutoff] for name, w in combined.items()}
        offset = cutoff
        tab, logs, scores = report(test, weights, scale, c, cohort)
        tables.append(tab)
        coeff.append(logs)
        for key in ("fixed", "direct"):
            np.testing.assert_array_equal(
                weights[key], np.broadcast_to(combined[key][0], weights[key].shape)
            )
        # Origin-level scores stay in the local cache for paired checks across
        # different caps. Only aggregate comparisons leave this directory.
        keep = ("history", "fixed", "separate")
        np.savez(
            CACHE / f"{cohort}_{tag}_case_scores.npz",
            **{f"{name}_{metric}": vals for name in keep for metric, vals in scores[name].items()},
        )
        print(
            cohort,
            c,
            tab.query('ref=="history" and method in ("joint_fit","joint_network")')
            .pivot(index="metric", columns="method", values="skill")
            .round(4)
            .to_string(),
            flush=True,
        )
    assert offset == len(combined["fixed"])
    pd.concat(tables, ignore_index=True).to_csv(HERE / f"scores_{tag}.csv", mode="x", index=False)
    pd.concat(coeff, ignore_index=True).to_csv(HERE / f"weights_{tag}.csv", mode="x", index=False)


if __name__ == "__main__":
    method.configure()
    if sys.argv[1] == "check":
        compare_reference()
    else:
        run(sys.argv[1])
