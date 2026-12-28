"""Validate all splits. Keep only group summaries in the research note."""

from fit import ARMS, EPOCHS, OUT, tr, np
from dual_stats import stats, record, summarise, boot
from pathlib import Path
import pandas as pd
import argparse

NOTE = Path(__file__).resolve().parents[4] / "results/papers/icml_forecast_families"
MODELS = ["t3", "t0"]
SOURCES = ["sense", "uci"]


def data(name, src, arm, n, l, cps):
    with np.load(OUT / f"{name}-{src}-base.npz") as f:
        base = f["cr"]
        future = f["future"]
        assert base.shape == (n, 2) and future.shape == (l, 2)
    res = np.zeros((4, len(EPOCHS) + 3, n, 4))
    later = np.zeros((4, l, 2))
    for r in range(4):
        counts = np.zeros((n, 3), int)
        for i in range(5):
            train, val, test, seed = tr.split(n, r, i)
            assert np.all(train.astype(int) + val + test == 1)
            counts += np.stack([train, val, test], 1)
            with np.load(OUT / f"{name}-{src}-{r}-{i}-{arm}.npz") as f:
                for k, v in zip(
                    ["train", "val", "test", "seed", "epochs"],
                    [train, val, test, seed, EPOCHS],
                    strict=True,
                ):
                    np.testing.assert_array_equal(f[k], v)
                loss = f["loss"]
                assert loss.shape == (16 * ((train.sum() + 127) // 128),)
                assert np.isfinite(loss).all()
                cr = f["cr"]
                assert cr.shape == (len(EPOCHS), n, 2)
                assert np.isfinite(cr).all() and (cr >= 0).all()
                np.testing.assert_allclose(base, cr[0], rtol=1e-6)
                best = int(f["best"])
                val_curve = np.array([v[val].mean() for v in cr])
                assert val_curve.argmin() == best
                early = np.argmin([v[val, 0].mean() for v in cr])
                other = "alternate" if arm == "fixed" else "fixed"
                with np.load(OUT / f"{name}-{src}-{r}-{i}-{other}.npz") as g:
                    assert np.array_equal(g["val"], val)
                    shared = np.argmin((cr[:, val].astype(float) + g["cr"][:, val]).mean((1, 2)))
                cps.append(
                    [
                        name,
                        src,
                        arm,
                        r,
                        i,
                        EPOCHS[best],
                        EPOCHS[early],
                        EPOCHS[shared],
                        val_curve[0],
                        val_curve[best],
                    ]
                )
                # Secondary check of a policy that selects only for the incumbent time.
                chosen = np.concatenate([cr, cr[[best, early, shared]]]).astype(float)
                res[r, :, :, :2] += chosen * train[:, None] / 3
                res[r, :, :, 2:] += chosen * test[:, None]
                if not best:
                    np.testing.assert_array_equal(f["future"], future)
                assert np.isfinite(f["future"]).all()
                later[r] += f["future"].astype(float) / 5
        np.testing.assert_array_equal(counts, np.tile([3, 1, 1], (n, 1)))
    np.testing.assert_allclose(res[:, 0, :, :2], res[:, 0, :, 2:], rtol=1e-6)
    return res, later, future


def pct(x, y):
    return 100 * (1 - y / x)


def estimates(name, src, rows, cps):
    meta, lmeta = stats(src)
    n, l = len(meta[0]), len(lmeta[0])
    earlier, later = {}, {}
    for arm in ARMS:
        earlier[arm], later[arm], base = data(name, src, arm, n, l, cps)
    for j, key in enumerate([*EPOCHS, "selected", "early_selection", "shared"]):
        z = boot(np.concatenate([earlier[a][:, j] for a in ARMS], 2), meta)
        fixed, alt = map(summarise, np.split(z, 2, axis=1))
        for arm, m in zip(ARMS, [fixed, alt], strict=True):
            record(rows, [name, src, key, arm], m)
        changes = {k: fixed[k] - alt[k] for k in ["gap_pp", "difference", "R_early", "R_mid"]}
        changes["absolute_gap_reduction"] = abs(fixed["gap_pp"]) - abs(alt["gap_pp"])
        record(rows, [name, src, key, "contrast"], changes)
    paths = {**later, "base": np.broadcast_to(base.astype(float), (4, l, 2))}
    draws = boot(np.concatenate(list(paths.values()), 2), lmeta)
    values = dict(zip(paths, np.split(draws, 3, axis=1), strict=True))
    for arm, z in values.items():
        e, m = z.T
        record(
            rows,
            [name, src, "later", arm],
            dict(
                early=e,
                midnight=m,
                benefit=pct(e, m),
                change_in_benefit=pct(e, m) - pct(*values["base"].T),
                difference_in_gains=(values["base"][:, 0] - e) - (values["base"][:, 1] - m),
                gain_early=pct(values["base"][:, 0], e),
                gain_midnight=pct(values["base"][:, 1], m),
            ),
        )
    e, m = values["fixed"].T
    ep, mp = values["alternate"].T
    record(
        rows,
        [name, src, "later", "contrast"],
        dict(early=pct(e, ep), midnight=pct(m, mp), joint=pct(e, mp)),
    )


def main(partial=False):
    rows, cps = [], []
    for name in MODELS:
        for src in SOURCES:
            files = list(OUT.glob(f"{name}-{src}-*-*-*.npz"))
            if len(files) != 40:
                if partial:
                    print("In progress", name, src, len(files))
                    continue
                raise RuntimeError(f"Incomplete {name}/{src}")
            estimates(name, src, rows, cps)
    if not rows:
        return
    frame = pd.DataFrame(
        rows, columns="model source stage arm metric value lo hi min_run max_run".split()
    )
    choices = pd.DataFrame(
        cps,
        columns="model source arm repetition fold selected early_selection shared val_initial val_selected".split(),
    )
    assert np.isfinite(frame.value).all()
    assert not frame.duplicated(["model", "source", "stage", "arm", "metric"]).any()
    print(
        frame[(frame.stage == "selected") & frame.metric.isin(["train", "held", "gap_pp"])]
        .round(2)
        .to_string(index=False)
    )
    print(
        frame[(frame.stage == "later") & (frame.arm == "contrast")].round(2).to_string(index=False)
    )
    print(pd.crosstab([choices.model, choices.source, choices.arm], choices.selected))
    if not partial:
        assert len(choices) == 160
        (NOTE / "tables").mkdir(exist_ok=True, parents=True)
        frame.to_csv(NOTE / "tables/estimates.csv", index=False)
        choices.to_csv(NOTE / "tables/validation.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    main(ap.parse_args().partial)
