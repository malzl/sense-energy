"""Refit exact protected and unprotected mixtures and compare validation-selected alternative forecasts."""

from repair import *
import weekly_controls as wc
from ablations import FAMILIES
from chronos_control import pipeline, panels as foundation
from pathlib import Path
import prior


def fastonly(data, c, train):
    meta, h, y = data
    pieces = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = h[sl]
        s = np.stack(list(laws(z, c, lo + (413 if train else 1709))), 1)
        v = np.ascontiguousarray(targets(s).transpose(0, 3, 1, 2))
        v.sort(-1)
        Q = grams(v, targets(y[sl]))
        pieces.append(Q)
    return np.concatenate(pieces)


def scores(tr, te):
    X, T, x, Q, vs = wc.design(tr, True)
    B, Z, x1, R, base = wc.design(te, False)
    m = mass(tr[0])
    val = pd.read_csv(prior.HERE / f"{task}_{src}_validation.csv")
    choice = {
        k: val.loc[val["selected_" + k], "method"].item()
        for k in ("joint_control", "any_control", "scalar", "analogue", "gaussian")
    }
    base.update(wc.extra(tr, te, [choice["analogue"], choice["gaussian"]], 1709))
    base.update(wc.direct((X, T, x, Q), (B, Z, x1), m))
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    obj = Q / scale[None, :, None, None]
    out = {
        key: {"ramp": 100 * base[choice[key]]} for key in ("joint_control", "any_control", "scalar")
    }
    out["history"] = {"ramp": 100 * base["history"]}
    for lab, mat in (("static_composite", obj.mean(1)), ("static_ramp", obj[:, 2])):
        w = solve(np.einsum("i,ijk->jk", m, mat))
        out[lab] = {"ramp": 100 * np.einsum("i,nij,j->n", w, R[:, 2], w)}
    ref = (
        pd.read_csv(prior.HERE / f"{task}_{src}_ramp.csv")
        .query('ref=="history"')
        .set_index("method")
    )
    for key in out:
        np.testing.assert_allclose(
            mass(te[0]) @ out[key]["ramp"], ref.loc[key, "mean"], atol=1.0e-6, rtol=0.0
        )
    return out, choice


def validation(tr, Q):
    meta = tr[0]
    dates = np.unique(meta.day)
    first = dates[4 * len(dates) // 5]
    ok = meta.day.to_numpy() >= first
    mean = mass(meta[ok]) @ Q[ok, 2].diagonal(axis1=1, axis2=2)
    return int(np.argmin(mean))


def compare(task, src, pipe=None):
    tr, te = prior.panels(task) if src == "local" else foundation(task, pipe)
    m = mass(tr[0])
    mm = mass(te[0])
    orig, choice = scores(tr, te)
    mapper = {
        "joint_control": "direct",
        "any_control": "nested",
        "static_composite": "fixed",
        "static_ramp": "separate",
        "scalar": "alternative",
        "single": "rank_choice",
    }
    outputs = []
    coeff = []
    for c in (-1.0e6, 0.0, 0.05, 0.20):
        Q = fastonly((tr[0], tr[1], tr[3]), c, True)
        R = fastonly((te[0], te[1], te[3]), c, False)
        scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
        b = Q / scale[None, :, None, None]
        rates = {"joint_fit": b[:, 1:].mean(1), "ramp_fit": b[:, 2]}
        dest = {mapper.get(k, k): v for k, v in orig.items()}
        single = validation(tr, Q)
        dest["rank_choice"] = {"ramp": 100 * R[:, 2, single, single]}
        for k, r in rates.items():
            w = solve(np.einsum("i,ijk->jk", m, r))
            p = np.einsum("j,ihjk,k->ih", w, R, w)
            dest[k] = {"ramp": 100 * p[:, 2]}
            if c >= 0:
                np.testing.assert_allclose(p[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
            coeff.append(
                dict(
                    task=task,
                    source=src,
                    power=c,
                    method=k,
                    single=KEY[single],
                    peak_skill=100 * (1 - (mm @ p[:, 0]) / (mm @ R[:, 0, 0, 0])),
                    total_skill=100 * (1 - (mm @ p[:, 1]) / (mm @ R[:, 1, 0, 0])),
                    **choice,
                    **dict(zip(KEY, w)),
                )
            )
        back = {v: k for k, v in mapper.items()}
        tab = comparisons(task, te[0], dest, 14).replace({"method": back, "ref": back})
        tab["power"] = c
        tab["source"] = src
        tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
        outputs.append(tab)
    all_scores = pd.concat(outputs, ignore_index=True)
    all_scores.to_csv(ROOT / f"{task}_{src}_controls.csv", index=False)
    pd.DataFrame(coeff).to_csv(ROOT / f"{task}_{src}_controls_weights.csv", index=False)
    print(
        task,
        src,
        all_scores.query('method=="joint_fit"')
        .pivot(index="power", columns="ref", values="skill")
        .round(2)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    src = sys.argv[1]
    pipe = pipeline() if src == "chronos" else None
    for task in sys.argv[2:]:
        compare(task, src, pipe)
