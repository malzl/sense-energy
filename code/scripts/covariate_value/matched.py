"""Restrict a completed Chronos-2 fit to the exact rows used for the matched refits."""

import numpy as np
from analyse import get
from data import OUT


def restrict(d, cap):
    later = d["fold"] == 2
    ix = []
    for site in np.unique(d["site"]):
        q = np.flatnonzero(later & (d["site"] == site))
        loc = np.linspace(0, len(q) - 1, min(len(q), cap)).round().astype(int)
        ix.extend(q[loc])
    ix = np.r_[np.flatnonzero(~later), ix]
    return {k: v[ix] if v.shape == later.shape else v for k, v in d.items()}


def main():
    for recipe in ("lora", "full", "zero"):
        f = OUT / f"sparse_21_c2_{recipe}_12.npz"
        if not f.exists():
            continue
        d = restrict(get(f), 32)
        d["mask"] = np.full((len(d["counts"]), 2), recipe != "zero", dtype=bool)
        tag = "zero" if recipe == "zero" else "11"
        # This is an evaluation subset of one existing fit, never an additional repetition.
        p = OUT / f"sparse_21_c2pair_{recipe}_12_{tag}_steps_default_32.npz"
        if not p.exists():
            tmp = p.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **d)
            tmp.replace(p)
        verify = OUT / "sparse_21_c3_direct_12_zero_0_0_32.npz"
        with np.load(verify) as t:
            for k in ("site", "day", "fold", "group"):
                np.testing.assert_array_equal(t[k], d[k])
    for f in OUT.glob("sparse_21_c2pair_full_12_*.npz"):
        orig = OUT / "sparse_21_c2_full_12.npz"
        if orig.exists():
            np.testing.assert_array_equal(get(f)["counts"], get(orig)["counts"])


if __name__ == "__main__":
    main()
