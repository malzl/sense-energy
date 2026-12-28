"""Signed score contrasts. Private fold inputs, aggregate outputs."""

from pathlib import Path

from arrange import KINDS, NAMES, split
from dual_stats import D, argparse, band, boot, cols, np, pd, record, stats, summarise


def identity():
    path = (
        Path(__file__).resolve().parents[4]
        / "results/papers/icml_forecast_audit/replication/tables/issue_values.csv"
    )
    data = pd.read_csv(path)
    rows = []
    for src in ("sense", "uci"):
        for name in ("bolt", "c2"):
            frame = data.query('src==@src and model==@name and arm=="incumbent" and 0<=extra<=15')
            x = frame.pivot(index="extra", columns="metric", values="mean")
            assert np.array_equal(x.index, np.arange(16))
            train, hold = x.train_loss.values, x.held_loss.values
            r = hold - train
            v, b = hold[0] - hold, train[0] - train
            diff = r[0] - r
            np.testing.assert_allclose(v - diff, b, atol=1e-10)
            np.testing.assert_allclose(r, x.gain, atol=1e-6)
            np.testing.assert_allclose(diff, x.lost, atol=1e-6)
            np.testing.assert_allclose(100 * r / r[0], x.retained, atol=1e-5)
            flip = (v > 0) & (b < 0)
            assert np.array_equal(flip, (v > 0) & (diff > v))
            print(
                name, src, (v > 0).sum(), flip.sum(), np.where(flip)[0], r[0], r[15], v[15], b[15]
            )
            for i in x.index:
                rows.append(
                    [
                        src,
                        name,
                        i,
                        train[i],
                        hold[i],
                        v[i],
                        b[i],
                        r[i],
                        diff[i],
                        100 * r[i] / r[0],
                        int(flip[i]),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "model",
            "extra",
            "training",
            "withheld",
            "value",
            "apparent",
            "gain",
            "difference",
            "retained_pct",
            "reversal",
        ],
    ).to_csv(D / "identity.csv", index=False)


def position():
    rows = []
    for src in ("sense", "uci"):
        meta, _ = stats(src)
        for name in NAMES:
            reps = []
            for r in range(4):
                t = h = 0
                for i in range(5):
                    a, b, c, seed = split(len(meta[0]), r, i)
                    with np.load(D / "arrange" / f"{src}_{name}_{r}_{i}.npz") as f:
                        assert (
                            np.array_equal(a, f["train"])
                            and np.array_equal(c, f["test"])
                            and seed == f["seed"]
                        )
                        assert list(f["kinds"]) == KINDS
                        x = f["cr"].astype(float)
                        assert x.shape == (len(a), 16, 5, 2)
                    t += x * a[:, None, None, None] / 3
                    h += x * c[:, None, None, None]
                reps.append(np.concatenate([t, h], axis=1))
            data = np.stack(reps)
            for u, scope in enumerate(("all", "last33")):
                cache = {}
                for j, kind in enumerate(KINDS):
                    v = boot(data[:, :, :, j, u], meta)
                    e, x = v[:, 0], v[:, 16]
                    re = x - e
                    cache[kind] = re[:, None] - (v[:, 16:] - v[:, :16])
                    for k in range(16):
                        m, y = v[:, k], v[:, 16 + k]
                        rm = y - m
                        gap = re - rm
                        np.testing.assert_allclose((x - y) - (e - m), gap, atol=1e-11)
                        z = dict(
                            R_early=re,
                            R_shift=rm,
                            difference=gap,
                            value=x - y,
                            apparent=e - m,
                            withheld=y,
                            training=m,
                        )
                        if band(re)[1] > 0 and np.all(re > 0):
                            z["retained_pct"] = 100 * rm / re
                        if kind == "mask":
                            z["actual_minus_mask"] = cache["actual"][:, k] - gap
                        if kind == "aligned":
                            z["actual_minus_aligned"] = cache["actual"][:, k] - gap
                        record(rows, [src, name, scope, kind, k], z)
            print(src, name, flush=True)
    cols(rows, "source model scope view extra", "positions")


def mixed():
    rows = []
    for src in ("sense", "uci"):
        meta, _ = stats(src)
        for ep in (1, 4):
            scores = {}
            for arm in ("omit", "open"):
                reps = []
                dose = []
                for r in range(4):
                    seen = held = counts = 0
                    for i in range(2):
                        with np.load(D / "mixed" / f"{r}_{i}_{arm}.npz") as f:
                            a = f[src + "_mask"]
                            if i == 0:
                                first = a
                            else:
                                assert np.array_equal(a, ~first)
                            loss = f[f"{src}_loss_{ep}"].astype(float)
                            seen += a[:, None] * loss
                            held += (~a)[:, None] * loss
                            count = f[f"{src}_dose_{ep}"].astype(float)
                            assert count[~a].max() == 0
                            counts += count
                    reps.append(np.concatenate([seen, held], axis=1))
                    dose.append(
                        np.stack(
                            [
                                counts.mean(1),
                                (counts > 0).mean(1),
                                (counts > 0).all(1),
                                (counts == 0).all(1),
                            ],
                            axis=1,
                        )
                    )
                if arm == "omit":
                    assert np.max(np.array(dose)[:, :, :3]) == 0
                    assert np.min(np.array(dose)[:, :, 3]) == 1
                x = boot(np.stack(reps), meta)
                d = boot(np.stack(dose), meta)
                for target, inds in [("history", [0, 1, 3, 4]), ("time", [1, 2, 4, 5])]:
                    z = summarise(x[:, inds])
                    if arm == "omit":
                        scores[target] = z
                    else:
                        for k in ("difference", "gap_pp", "R_early", "R_mid", "value", "apparent"):
                            z[k + "_minus_omit"] = z[k] - scores[target][k]
                        for k, v in zip(
                            [
                                "mean_count",
                                "fraction_steps",
                                "fraction_days_complete",
                                "fraction_days_none",
                            ],
                            d.T,
                            strict=True,
                        ):
                            z[k] = v
                    record(rows, [src, ep, arm, target], z)
    cols(rows, "source passes arm comparison", "mixed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["identity", "position", "mixed"])
    globals()[ap.parse_args().stage]()
