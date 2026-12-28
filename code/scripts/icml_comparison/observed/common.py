"""Common case selection and CRPS for released electricity forecasters."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/observed"
os.umask(0o077)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "code/scripts/icml_2027"))
sys.path.insert(0, str(ROOT / "code/scripts/icml_path_pilots"))
DECILES = np.arange(1, 10) / 10
CONFIGS = ("sense", "uci")
ORIGINS = ("early", "late")


def cases(source):
    from experiments import OLD
    from trials import make

    if source == "sense":
        from raw_sense import PANEL_SHA256

        with np.load(OLD / "panel.npz") as f:
            assert hashlib.sha256(f["y"].tobytes()).hexdigest() == PANEL_SHA256
    d = make(source, False)
    t = d["train"]
    j = np.unique(d["series"][t], return_inverse=True)[1]
    result = dict(
        x=d["x"][t].astype("f"), scale=d["scale"][t], day=d["day"][t], j=j, groups=d["groups"][t]
    )
    assert (len(j), len(np.unique(result["day"])), len(np.unique(j))) == (
        (636, 308, 55) if source == "sense" else (820, 280, 64)
    )
    return result


def crps(q, d):
    from experiments import member_crps

    assert q.shape == (len(d["scale"]), 48, 9) and np.isfinite(q).all()
    ensemble = np.repeat(q.astype(float), [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=2)
    return member_crps(ensemble, d["x"][:, -48:].astype(float), axis=2).mean(1) / d["scale"]


def save(name, vals):
    assert set(vals) == set(CONFIGS)
    for k, x in vals.items():
        assert x.shape == (636 if k == "sense" else 820, 2) and np.isfinite(x).all()
    dest = OUT / (name + ".npz")
    temp = dest.with_suffix(".partial.npz")
    np.savez(temp, **vals)
    temp.replace(dest)


def context(d, origin):
    n = 336 if origin == "early" else 351
    return d["x"][:, :n].copy(), 351 - n


def repaired(a):
    ix = np.arange(a.shape[1])
    out = a.copy()
    for i in np.flatnonzero(~np.isfinite(a).all(1)):
        mask = np.isfinite(a[i])
        out[i] = np.interp(ix, ix[mask], a[i, mask])
    return out
