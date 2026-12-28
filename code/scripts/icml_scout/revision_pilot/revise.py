# ruff: noqa: UP031
"""Pilot: efficiency of forecast revisions between nested information sets.
e = median - truth. coarse c, fine f, D = e_c - e_f = m_c - m_f.
Optimal step lam* = sum(e_c*D)/sum(D^2): the best forecast on the line m_c + lam*(m_f - m_c).
lam*=1 rational use of the extra information; <1 over-reaction; >1 under-reaction.
Identity: MSE_c - MSE_f = mean(D^2) * (2*lam* - 1)."""

import sys

import numpy as np
from load import ANCHORS, OFF, ROOT, get

rng = np.random.default_rng(20261225)
main = np.load(ROOT / "main.npz")
CHP = main["chp"].astype(bool)  # noqa: E702
NB = 14
BLK = np.arange(len(ANCHORS)) // NB
B = BLK.max() + 1  # noqa: E702
DRAWS = rng.integers(0, B, size=(999, B))


def stats(ec, ef):
    """ec, ef: [date, ..., site, lead-like 7*48] -> sums [block, site, 7, 5] of (n, ec*D, D^2, ec^2, ef^2)."""
    ok = np.isfinite(ec) & np.isfinite(ef)
    ec = np.where(ok, ec, 0).astype("f8")
    ef = np.where(ok, ef, 0).astype("f8")
    d = ec - ef  # noqa: E702
    v = np.stack(
        [ok.astype("f8"), ec * d, d * d, ec * ec, ef * ef], -1
    )  # [date, off?, site, lead, 5]
    if v.ndim == 5:
        v = v.sum(1)
    nd, ns, nl, _ = v.shape
    pad = (-nl) % 48
    if pad:
        v = np.concatenate([v, np.zeros((nd, ns, pad, 5))], 2)
    v = v.reshape(nd, ns, -1, 48, 5).sum(3)  # [date, site, day, 5]
    out = np.zeros((B,) + v.shape[1:])
    np.add.at(out, BLK[:nd] if nd == len(BLK) else None, v)
    return out


def summarise(S, sites=None):
    """S [block, site, day, 5] -> lam*, CI, rms revision, mse change (per cent of coarse mse) by day and overall."""
    if sites is not None:
        S = S[:, sites]

    def lam(T):  # T [.., 5] summed over what is wanted
        return T[..., 1] / T[..., 2]

    rows = []
    for name, T in [(f"d{k + 1}", S[:, :, k]) for k in range(S.shape[2])] + [("all", S.sum(2))]:
        tot = T.sum((0, 1))
        if tot[0] == 0:
            continue
        boot = T.sum(1)[DRAWS].sum(1)  # [999, 5]
        lb = np.percentile(lam(boot), [2.5, 97.5])
        per_site = lam(T.sum(0))
        per_site = per_site[np.isfinite(per_site)]  # noqa: E702
        gain = (tot[3] - tot[4]) / tot[3] * 100
        gb = np.percentile((boot[:, 3] - boot[:, 4]) / boot[:, 3] * 100, [2.5, 97.5])
        rows.append(
            (
                name,
                lam(tot),
                lb[0],
                lb[1],
                np.median(per_site),
                float((per_site < 1).mean()),
                np.sqrt(tot[2] / tot[0]),
                np.sqrt(tot[3] / tot[0]),
                gain,
                gb[0],
                gb[1],
            )
        )
    return rows


def show(title, S):
    print(f"\n## {title}")
    for label, sites in (("all 77 sites", None), ("without CHP", ~CHP)):
        print(
            f"  [{label}]  bucket  lam*  [95% CI]   median site lam*  share sites<1   rms revision  rmse coarse  MSE gain % [CI]"
        )
        for r in summarise(S, sites):
            print(
                "     %-4s %6.3f [%6.3f, %6.3f]   %6.3f   %4.2f      %6.4f  %6.4f   %6.2f [%6.2f, %6.2f]"
                % r
            )  # noqa: UP031


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cov":
        for c, f in [a.split(":") for a in sys.argv[2:]]:
            show(f"same issue: {c} -> {f}", stats(np.asarray(get(c)), np.asarray(get(f))))
    if mode == "upd":
        step = int(sys.argv[2])  # issues of 6 h: 1 = six hours later, 4 = a day later
        org = (ANCHORS[:, None] + np.array(OFF)[None, :]).ravel()
        for key in sys.argv[3:]:
            E = np.asarray(get(key)).reshape(-1, 77, 336)
            s = np.flatnonzero(org[step:] - org[:-step] == 12 * step)
            L = 336 - 12 * step
            ec = E[s][:, :, 12 * step :]
            ef = E[s + step][:, :, :L]  # noqa: E702
            ok = np.isfinite(ec) & np.isfinite(ef)
            ec = np.where(ok, ec, 0).astype("f8")
            ef = np.where(ok, ef, 0).astype("f8")
            d = ec - ef  # noqa: E702
            v = np.stack([ok.astype("f8"), ec * d, d * d, ec * ec, ef * ef], -1)
            pad = (-L) % 48
            v = (
                np.concatenate([v, np.zeros(v.shape[:2] + (pad, 5))], 2)
                .reshape(len(s), 77, -1, 48, 5)
                .sum(3)
            )
            S = np.zeros((B, 77, v.shape[2], 5))
            np.add.at(S, BLK[(s + step) // 4], v)  # noqa: E702
            show(f"update after {6 * step} h: {key} (bucket = day of the later forecast lead)", S)
            if step == 1:  # label-free: correlation of successive revisions for the same target
                s2 = np.flatnonzero((org[2:] - org[:-2] == 24) & (org[1:-1] - org[:-2] == 12))
                r1 = E[s2][:, :, 24:] - E[s2 + 1][:, :, 12:324]
                r2 = E[s2 + 1][:, :, 12:324] - E[s2 + 2][:, :, :312]
                ok = np.isfinite(r1) & np.isfinite(r2)
                for label, m in (("all sites", np.ones(77, bool)), ("without CHP", ~CHP)):
                    a = r1[:, m][ok[:, m]].astype("f8")
                    b = r2[:, m][ok[:, m]].astype("f8")  # noqa: E702
                    print(
                        f"  successive 6-h revisions, same target, {label}: corr = {np.corrcoef(a, b)[0, 1]:+.3f}  (n = {a.size:,})"
                    )
