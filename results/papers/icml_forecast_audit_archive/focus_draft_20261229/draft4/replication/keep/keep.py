"""Repeat fits of the eight-dataset study and keep every forecast (practice/PROTOCOL.md, study O).

    CUDA_VISIBLE_DEVICES=0 python -Bu keep.py domains/bolt.py [datasets]
    CUDA_VISIBLE_DEVICES=0 python -Bu keep.py families/fit.py t3 --datasets sense uci
    CUDA_VISIBLE_DEVICES=0 python -Bu keep.py domains/cross.py t3      (also domains/weekly.py, domains/cloud.py; t0 alike)

The original scripts run unchanged. Three things of their shared module are replaced: `crps` also records the forecasts
it scores, `save` writes them beside the scores, and the output folder is a new one. The folders of the first run are
only read: each repeated fit is compared with the stored one. Files hold forecasts for single series and stay local.
"""

import os
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
CODE = ROOT / "code/scripts/icml_comparison"
OLD = [ROOT / "results/experiments/icml_comparison" / d for d in ("domains", "families")]
NEW = Path(os.environ.get("KEEP_RUNS", ROOT / "results/experiments/icml_comparison/keep/domains"))
TAU = (np.arange(1, 10) / 10)[:, None]
MASS = np.array([0.15] + [0.1] * 7 + [0.15])[:, None]
CENTRE = 2 * MASS.cumsum(0) - 1 - MASS
REC = []  # (deciles, outcomes) of every batch scored since the last file


def scores(q, y):
    """CRPS of the nine sorted deciles, twice the mean pinball loss of the deciles as issued, absolute error of the
    median. q: (..., targets, 9, leads), y: (targets, leads). Returns (..., targets, 3)."""
    q, y = q.astype(np.float64), y.astype(np.float64)[:, None, :]
    s = np.sort(q, -2)
    d = y - q
    cr = ((np.abs(s - y) - s * CENTRE) * MASS).sum(-2).mean(-1)
    pin = (2 * np.maximum(TAU * d, (TAU - 1) * d)).mean((-2, -1))
    return np.stack([cr, pin, np.abs(d[..., 4, :]).mean(-1)], -1)


def take(rows):
    """Forecasts of the last scoring call, which covered `rows` targets at the early origin and then at the update."""
    q, y, n = [], [], 0
    while n < 2 * rows:
        a, b = REC.pop()
        q.append(a)
        y.append(b)
        n += len(a)
    assert n == 2 * rows, (n, rows)
    q, y = np.concatenate(q[::-1]), np.concatenate(y[::-1])
    assert np.array_equal(y[:rows], y[rows:])
    return q.reshape(2, rows, *q.shape[1:]), y[:rows]


def scaled(q, y, saved):
    """The three scores in the units of the saved CRPS (targets, 2), and the scale that the saved values imply."""
    raw = scores(q, y).transpose(1, 0, 2)  # targets, origins, scores
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(saved > 0, raw[..., 0] / saved, np.nan)
        scale = np.nanmedian(ratio, 1)
    scale = np.where(np.isfinite(scale), scale, 1.0)
    out = raw / scale[:, None, None]
    np.testing.assert_allclose(out[..., 0], saved, rtol=2e-3, atol=2e-4)
    return out.astype("f"), scale


def install(tr):
    crps0, save0 = tr.crps, tr.save

    def crps(pred, y):
        REC.append((pred.detach().float().cpu().numpy(), y.detach().float().cpu().numpy()))
        return crps0(pred, y)

    def save(path, **v):
        fit, n, out = "best" in v, v["cr"].shape[-2], {}
        if not fit or v["best"]:
            q, y = take(len(v["future"]))
            out["q_later"], out["s_later"] = q, scaled(q, y, v["future"])[0]
            if not fit:
                out["y_later"] = y
        if fit:
            q, y = take(n)  # the check of the chosen checkpoint repeats one of the calls below
            calls = [take(n)[0] for _ in range(len(v["cr"]) - 1)][::-1]
            assert np.array_equal(q, calls[v["best"] - 1] if v["best"] else q)
            out["q"] = np.stack(calls)
            out["s"] = np.stack([scaled(c, y, s)[0] for c, s in zip(calls, v["cr"][1:], strict=True)])
        else:
            q, y = take(n)
            out["q"], out["y"] = q[None], y
            out["s"], out["scale"] = scaled(q, y, v["cr"])
        REC.clear()
        old = next((d / path.name for d in OLD if (d / path.name).exists()), None)
        if old is not None:
            with np.load(old) as f:
                gap = [float(np.abs(f[k] / np.maximum(v[k], 1e-9) - 1).max()) for k in ("cr", "future")]
                same = bool(not fit or int(f["best"]) == int(v["best"]))
            out["against_first_run"] = np.array([*gap, same])
            print(f"   first run: CRPS within {gap[0]:.1e}, later within {gap[1]:.1e}, same checkpoint {same}", flush=True)
        store = NEW / "forecasts"
        store.mkdir(parents=True, exist_ok=True)
        part = store / (path.stem + ".part")
        with part.open("wb") as f:
            np.savez_compressed(f, **out)
        part.replace(store / path.name)
        save0(path, **v)

    tr.crps, tr.save = crps, save


def main():
    entry, *args = sys.argv[1:]
    for d in ("families", "domains"):
        sys.path.insert(0, str(CODE / d))
    os.umask(0o077)
    NEW.mkdir(parents=True, exist_ok=True)
    import panels

    # `transfer` keeps its folder: domains/bolt.py reads the scores of an earlier study there to check its SENSE and Portugal fits
    for name in ("panels", "fit", "models"):
        if hasattr(sys.modules.get(name), "OUT"):
            sys.modules[name].OUT = NEW
    install(panels.tr)
    sys.argv = [entry, *args]
    runpy.run_path(str(CODE / entry), run_name="__main__")


if __name__ == "__main__":
    main()
