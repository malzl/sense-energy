"""Checks on issue times, forecast comparisons, and the inputs to both new figures."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import issue_c2 as c2
import issue_summary as est

ROOT = Path(__file__).parent
D = ROOT / "tables"


def test_design():
    x = torch.arange(20 * 399).reshape(20, 399).float() + 1
    for arm in c2.ARMS:
        i, t = c2.plan(len(x), 120, arm)
        assert i.shape == t.shape == (1000, 256)
        if arm == "incumbent":
            ref = i
        np.testing.assert_array_equal(i, ref)
        if arm == "native":
            assert (t.min(), t.max()) == (63, 336)
        if arm == "uniform":
            assert (t.min(), t.max()) == (335, 351)
        ids = i[:20].copy()
        pos = t[:20].copy()
        if arm == "uniform":
            pos[0, :3] = [335, 336, 351]
        if arm == "native":
            pos[0, :2] = [63, 336]
        data = c2.bank(x, ids, pos, arm)
        for k, r, p in zip(
            data[0], ids[0], pos[0], strict=True
        ):
            assert k[: 351 - p].isnan().all()
            torch.testing.assert_close(k[351 - p : 351], x[r, :p])
            label = torch.full((64,), float("nan"))
            if arm == "native":
                label[:63] = x[r, p : p + 63]
            else:
                label[351 - p : 399 - p] = x[r, 351:]
            torch.testing.assert_close(k[351:], label, equal_nan=True)


def test_two_shares():
    data = pd.read_csv(D / "grid_selected.csv")
    got = est.grid_shares(data)
    saved = pd.read_csv(D / "issue_shares.csv")
    pd.testing.assert_frame_equal(got, saved, rtol=1.0e-7)
    assert len(got) == 10
    assert (got[got.model == "ttm"].captured < 0).all()
    assert got[got.model == "c2"].captured.min() > 90


def test_data():
    rows = pd.read_csv(D / "issue_values.csv")
    assert set(zip(rows.model, rows.src)) == {
        ("bolt", "sense"),
        ("bolt", "uci"),
        ("bolt", "noaa"),
        ("c2", "sense"),
        ("c2", "uci"),
    }
    assert rows[["mean", "minimum", "maximum", "lo", "hi"]].notna().all().all()
    assert (rows.lo <= rows.hi).all()
    for (model, src), q in rows.groupby(["model", "src"]):
        frame = q.pivot(index="extra", columns=["arm", "metric"], values="mean")

        def u(arm, metric):
            return frame[arm, metric].dropna()

        tr = u("incumbent", "train_loss")
        he = u("incumbent", "held_loss")
        r = u("incumbent", "gain")
        assert len(tr) == len(he) == len(r) == 17
        np.testing.assert_allclose(he - tr, r, atol=2.0e-7)
        np.testing.assert_allclose(
            he.loc[0] - he - (r.loc[0] - r), tr.loc[0] - tr, atol=2.0e-7
        )
        l = u("incumbent", "later_loss")
        if src != "noaa":
            z = u("initial", "later_loss")
            f = u("incumbent", "fine_gain")
            np.testing.assert_allclose(z - l, f, atol=2.0e-7)
            np.testing.assert_allclose(
                z.loc[0] - z - (f.loc[0] - f), l.loc[0] - l, atol=2.0e-7
            )
        for a in c2.ARMS:
            for k in ("train", "held", "later"):
                v = u(a, k + "_loss")
                np.testing.assert_allclose(est.gain(v.loc[0], v), u(a, k), atol=2.0e-6)
            np.testing.assert_allclose(
                u(a, "held") - u(a, "train"), u(a, "gap"), atol=2.0e-7
            )
            np.testing.assert_allclose(
                u(a, "policy").loc[15],
                est.gain(l.loc[0], u(a, "later_loss").loc[15]),
                atol=2.0e-6,
            )
        if model == "bolt" and src != "noaa":
            assert u("incumbent", "train").loc[1:].max() < 0
            ref = pd.read_csv(D / "repetitions.csv").set_index(["src", "metric"])
            for a, k in zip(
                c2.ARMS, ("update", "uniform", "dedicated", "sampled"), strict=True
            ):
                out = q[(q.arm == a) & (q.metric == "policy")].iloc[0]
                np.testing.assert_allclose(
                    out[["mean", "lo", "hi"]].astype(float),
                    ref.loc[(src, k), ["estimate", "joint_lo", "joint_hi"]].astype(
                        float
                    ),
                    atol=2.0e-6,
                )
        if model == "bolt" and src != "noaa":
            v = pd.read_csv(D / "transfer_curves.csv")
            b = v[
                (v.src == src) & (v.arm == "incumbent") & (v.metric == "train_value")
            ].sort_values("extra")
            np.testing.assert_allclose(u("incumbent", "train"), b["mean"], atol=1e-6)


def test_twenty_fits_per_setting():
    q = pd.read_csv(D / "issue_checks.csv").set_index(
        ["src", "model", "arm"], verify_integrity=True
    )
    assert len(q) == 20 and (q.highest <= 1000).all() and (q.lowest >= 0).all()
    assert (q.highest >= q["median"]).all() and (q["median"] >= q.lowest).all()
    assert (q.wins <= q.total).all() and (q.wins >= 0).all()
