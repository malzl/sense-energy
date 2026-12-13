"""Scores, site-scaled aggregation and paired block bootstrap for the v2 benchmark.

    .venv/bin/python code/scripts/hospital_forecast_v2/score.py table      # all models, all leads
    .venv/bin/python code/scripts/hospital_forecast_v2/score.py pairs      # paired contrasts

Primary score: WIS from the 7 quantiles 0.05..0.95 (twice the mean pinball loss), per scored slot.
A site's score is its mean WIS over scored slots divided by its fixed pre-test mean import
(roster.scale_kwh), in percent; sites count equally. CRPS uses all 13 levels.
"""

import argparse

import numpy as np
import pandas as pd
from common import LEADS, LEVELS, MEDIAN, OUT, WIS_INDEX, WIS_LEVELS, load_cases, load_panel

DRAWS = 3999


def crps13(y, q, levels=LEVELS):
    """Exact CRPS of the piecewise-linear quantile function with constant tails (as the archive)."""
    total = y.astype(float) / 2
    for i, (lo, hi) in enumerate(zip(np.r_[0, levels], np.r_[levels, 1], strict=True)):
        start = q[:, max(0, i - 1)].astype(float)
        end = q[:, min(i, q.shape[1] - 1)].astype(float)
        width = hi - lo
        rise = end - start
        positive = np.where(
            start >= y,
            (start + end) / 2 - y,
            np.where(end <= y, 0, (end - y) ** 2 / (2 * np.where(rise > 0, rise, 1))),
        )
        total += width * (positive - start * (lo + width / 2) - rise * (lo / 2 + width / 3))
    return np.maximum(2 * total, 0)


def wis(y, q7):
    """Twice the mean pinball loss over the 7 WIS quantiles; y (n,), q7 (n, 7)."""
    tau = WIS_LEVELS[None, :]
    d = y[:, None] - q7
    return 2 * np.mean(np.maximum(tau * d, (tau - 1) * d), axis=1)


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


class Panel:
    """Scored slots of a set of cases; one row per scored slot, with site, day and block ids."""

    def __init__(self, cases, a, roster, *, zeros=False, block_days=14, extra_mask=None):
        t = cases["first"].to_numpy()[:, None] + np.arange(48)
        j = cases.j.to_numpy()[:, None]
        y = (a["y0"] if zeros else a["y"])[t, j]
        mask = np.isfinite(y) & ~cases.clock_change.to_numpy()[:, None]
        if extra_mask is not None:
            mask &= extra_mask
        self.mask = mask
        self.case, self.slotpos = np.nonzero(mask)
        self.y = y[mask].astype("float64")
        self.site = cases.j.to_numpy()[self.case]
        self.day = cases.day.to_numpy()[self.case]
        self.scale = roster.set_index("j").scale_kwh.reindex(self.site).to_numpy()
        self.trust = roster.set_index("j").trust.reindex(self.site).to_numpy()
        d0 = pd.Timestamp(cases.day.min())
        self.block = ((pd.to_datetime(self.day) - d0).days // block_days).to_numpy()
        self.sites = np.unique(self.site)

    def losses(self, q):
        """Per-slot losses of a (cases, 48, 13) forecast on this panel."""
        q = np.asarray(q)[self.mask].astype("float64")
        if np.any(np.diff(q, axis=1) < -1e-6):
            raise ValueError("crossed quantiles")
        lo, hi = q[:, 1], q[:, -2]  # 0.10 and 0.90
        return {
            "wis": wis(self.y, q[:, WIS_INDEX]),
            "crps": crps13(self.y, q, LEVELS),
            "ae": np.abs(q[:, MEDIAN] - self.y),
            "bias": q[:, MEDIAN] - self.y,
            "cover80": ((lo <= self.y) & (self.y <= hi)).astype(float),
            "width80": hi - lo,
            "q90": pinball(self.y, q[:, -2], 0.9),
        }

    def site_means(self, v):
        n = np.bincount(self.site, minlength=self.sites.max() + 1)
        s = np.bincount(self.site, weights=v, minlength=self.sites.max() + 1)
        return s[self.sites] / n[self.sites]

    def scaled(self, v):
        """Equal-site mean of site mean loss / fixed pre-test mean import, in percent."""
        scale = pd.Series(self.scale).groupby(self.site).first().reindex(self.sites).to_numpy()
        return 100 * np.mean(self.site_means(v) / scale)

    def summary(self, q):
        L = self.losses(q)
        out = {k: self.scaled(L[k]) for k in ("wis", "crps", "ae", "bias", "q90")}
        out["cover80"] = 100 * L["cover80"].mean()
        out["width80_kwh"] = L["width80"].mean()
        out["wis_kwh"] = L["wis"].mean()
        tr = pd.DataFrame({"t": self.trust, "s": self.site, "v": L["wis"] / self.scale})
        out["wis_trust_equal"] = 100 * tr.groupby(["t", "s"]).v.mean().groupby("t").mean().mean()
        out["slots"] = len(self.y)
        out["sites"] = len(self.sites)
        out["days"] = len(np.unique(self.day))
        return out, L

    def paired(self, va, vb, draws=DRAWS, seed=413):
        """Scaled difference (a - b) with a joint block bootstrap over calendar blocks."""
        d = (va - vb) / self.scale
        blocks = np.unique(self.block)
        nb, ns = len(blocks), self.sites.max() + 1
        bi = np.searchsorted(blocks, self.block)
        cell = bi * ns + self.site
        s = np.bincount(cell, weights=d, minlength=nb * ns).reshape(nb, ns)[:, self.sites]
        n = np.bincount(cell, minlength=nb * ns).reshape(nb, ns)[:, self.sites]
        est = 100 * np.mean(s.sum(0) / n.sum(0))
        w = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=draws)
        ss, nn = w @ s, w @ n
        ok = (nn > 0).all(axis=1)
        boot = 100 * np.mean(ss[ok] / nn[ok], axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        site_d = s.sum(0) / n.sum(0)
        return dict(
            change=est,
            lo=lo,
            hi=hi,
            blocks=nb,
            draws=int(ok.sum()),
            sites_better=int((site_d < 0).sum()),
            sites=len(site_d),
        )


def test_cases(lead):
    c = load_cases(lead)
    return c[c.split.eq("test") & c.eligible].reset_index(drop=True)


def available(lead):
    folder = OUT / "forecasts" / f"d{lead:02d}"
    return sorted(p.stem for p in folder.glob("*.npy") if not p.stem.endswith(".tmp"))


def table(args):
    a, roster = load_panel()
    rows = []
    for lead in LEADS:
        cases = test_cases(lead)
        common = None
        if args.common:
            sets = [test_cases(h)[["day", "j"]] for h in LEADS]
            keyset = sets[0]
            for s in sets[1:]:
                keyset = keyset.merge(s)
            common = cases.merge(keyset.assign(_c=True), how="left")._c.fillna(False).to_numpy()
        panel = Panel(
            cases if common is None else cases[common].reset_index(drop=True),
            a,
            roster,
            zeros=args.zeros,
        )
        for model in available(lead):
            q = np.load(OUT / "forecasts" / f"d{lead:02d}" / f"{model}.npy")
            if len(q) != len(cases):
                print("skip", model, lead, len(q), len(cases))
                continue
            if common is not None:
                q = q[common]
            s, _ = panel.summary(q)
            rows.append(dict(lead=lead, model=model, **s))
    t = pd.DataFrame(rows)
    name = "scores" + ("_common" if args.common else "") + ("_zeros" if args.zeros else "")
    (OUT / "scores").mkdir(exist_ok=True)
    t.to_csv(OUT / "scores" / f"{name}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.round(3).to_string(index=False))


def pairs(args):
    a, roster = load_panel()
    rows = []
    for lead in LEADS:
        cases = test_cases(lead)
        panel = Panel(cases, a, roster, block_days=args.block)
        have = set(available(lead))
        cache = {}

        def L(m, cache=cache, panel=panel, lead=lead):
            if m not in cache:
                cache[m] = panel.losses(np.load(OUT / "forecasts" / f"d{lead:02d}" / f"{m}.npy"))
            return cache[m]

        for spec in args.pairs:
            m1, m2 = spec.split("-")
            if m1 in have and m2 in have:
                r = panel.paired(L(m1)["wis"], L(m2)["wis"])
                rows.append(dict(lead=lead, a=m1, b=m2, block_days=args.block, **r))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "scores" / f"pairs_b{args.block}.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["table", "pairs"])
    p.add_argument("--common", action="store_true")
    p.add_argument("--zeros", action="store_true")
    p.add_argument("--block", type=int, default=14)
    p.add_argument("--pairs", nargs="*", default=[])
    args = p.parse_args()
    {"table": table, "pairs": pairs}[args.what](args)
