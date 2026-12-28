"""Scores, site-scaled aggregation and paired block bootstrap for the v2 benchmark.

    .venv/bin/python code/scripts/hospital_forecast_v2/score.py native  # full Chronos-3 distributions
    .venv/bin/python code/scripts/hospital_forecast_v2/score.py table   # original common-grid table
    .venv/bin/python code/scripts/hospital_forecast_v2/score.py pairs   # original WIS contrasts

CRPS integrates the supplied quantile function, including both tails. Report WIS at the
original seven fixed probabilities as a separate diagnostic. Scale losses by each site's
fixed pre-test mean import (roster.scale_kwh) and give sites equal weight.
"""

import argparse

import numpy as np
import pandas as pd
from common import LEADS, LEVELS, OUT, WIS_LEVELS, load_cases, load_panel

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

    def losses(self, q, levels=LEVELS):
        """Per-slot losses. Never infer a quantile's probability from its column number."""
        levels = np.asarray(levels, dtype=float)
        if (
            levels.ndim != 1
            or q.shape != (*self.mask.shape, len(levels))
            or not np.all(np.diff(levels) > 0)
            or not 0 < levels[0] < levels[-1] < 1
        ):
            raise ValueError("Invalid levels or incompatible forecast shape")
        ix = np.searchsorted(levels, WIS_LEVELS)
        if ix[-1] >= len(levels) or not np.array_equal(levels[ix], WIS_LEVELS):
            raise ValueError("Missing quantiles for WIS, median or central 80% interval")
        # Bound working memory for million-row, 103-level panels.
        crps = np.empty_like(self.y)
        q7 = np.empty((len(self.y), len(ix)))
        for start in range(0, len(self.y), 32768):
            s = slice(start, start + 32768)
            part = q[self.case[s], self.slotpos[s]].astype(float)
            if not np.isfinite(part).all() or np.any(np.diff(part, axis=1) < -1e-6):
                raise ValueError("Missing or crossed quantiles")
            crps[s] = crps13(self.y[s], part, levels)
            q7[s] = part[:, ix]
        lo, median, hi = q7[:, [1, 3, 5]].T
        return {
            "wis": wis(self.y, q7),
            "crps": crps,
            "ae": np.abs(median - self.y),
            "bias": median - self.y,
            "cover80": ((lo <= self.y) & (self.y <= hi)).astype(float),
            "width80": hi - lo,
            "q90": pinball(self.y, hi, 0.9),
        }

    def site_means(self, v):
        n = np.bincount(self.site, minlength=self.sites.max() + 1)
        s = np.bincount(self.site, weights=v, minlength=self.sites.max() + 1)
        return s[self.sites] / n[self.sites]

    def scaled(self, v):
        """Equal-site mean of site mean loss / fixed pre-test mean import, in percent."""
        scale = pd.Series(self.scale).groupby(self.site).first().reindex(self.sites).to_numpy()
        return 100 * np.mean(self.site_means(v) / scale)

    def summary(self, q, levels=LEVELS):
        L = self.losses(q, levels)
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


def native_forecast(lead, name, cases):
    """Read complete native output or the original matched temperature replay."""
    path = OUT / "forecasts_native" / f"d{lead:02d}" / f"{name}.npz"
    keys = cases[["j", "first", "last"]].to_numpy()
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["keys"], keys)
            levels, q = f["levels"], f["raw"]
        q.sort(axis=-1)
        np.maximum(q, 0, out=q)
    elif lead == 1 and name == "large_c32768_temp":
        cache = OUT.parent / "clinical_review/revision/private"
        np.testing.assert_array_equal(np.load(cache / "keys.npy"), keys)
        q = np.full((len(cases), 48, 103), np.nan, np.float32)
        seen = np.zeros(len(cases), bool)
        for part in ("clinical_slots", "partial0", "partial1"):
            with np.load(cache / f"{part}.npz") as f:
                ids = f["ids"]
                if part == "clinical_slots":
                    levels = f["levels"]
                np.testing.assert_array_equal(levels, f["levels"])
                if seen[ids].any() or len(np.unique(ids)) != len(ids):
                    raise ValueError(f"Duplicate rows in {part}")
                q[ids] = f["q"]
                seen[ids] = True
        np.testing.assert_array_equal(seen, (cases.observed > 0) & ~cases.clock_change)
    else:
        raise FileNotFoundError(path)
    if len(levels) != 103 or levels[0] != 0.001 or levels[-1] != 0.999:
        raise ValueError(f"{name} does not contain the full Chronos-3 distribution")
    return q, levels


def native(args):
    """Score only complete native archives, never substitute interpolated predictions."""
    a, roster = load_panel()
    rows, pairs_out = [], []
    for lead in args.lead:
        folder = OUT / "forecasts_native" / f"d{lead:02d}"
        names = {p.stem for p in folder.glob("*.npz") if not p.stem.endswith(".tmp")}
        if lead == 1:
            names.add("large_c32768_temp")
        if not names:
            continue
        cases = test_cases(lead)
        panel = Panel(cases, a, roster, block_days=args.block)
        losses = {}
        for name in sorted(names):
            q, levels = native_forecast(lead, name, cases)
            row, metrics = panel.summary(q, levels)
            del q
            losses[name] = metrics["crps"]
            ci = panel.paired(losses[name], np.zeros_like(panel.y))
            rows.append(
                dict(
                    lead=lead,
                    model=name,
                    levels=len(levels),
                    crps_lo=ci["lo"],
                    crps_hi=ci["hi"],
                    cover80_site=100 * panel.site_means(metrics["cover80"]).mean(),
                    width80=panel.scaled(metrics["width80"]),
                    **row,
                )
            )
            print(lead, name, len(levels), row["crps"], flush=True)
        for arm, ref in [
            ("flag", "none"),
            ("tempclim", "flag"),
            ("temp", "tempclim"),
            ("temp", "flag"),
            ("temp", "none"),
        ]:
            new, base = (f"large_c32768_{x}" for x in (arm, ref))
            if new in losses and base in losses:
                pairs_out.append(
                    dict(
                        lead=lead,
                        model=new,
                        reference=base,
                        levels=103,
                        **panel.paired(losses[new], losses[base]),
                    )
                )
    if not rows:
        raise FileNotFoundError("No complete native forecasts for the requested leads")
    dest = OUT / "scores"
    dest.mkdir(exist_ok=True)
    for stem, data in [("native", rows), ("native_pairs", pairs_out)]:
        if data:
            tmp = dest / f"{stem}.tmp.csv"
            pd.DataFrame(data).to_csv(tmp, index=False)
            tmp.replace(dest / f"{stem}.csv")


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
    p.add_argument("what", choices=["native", "table", "pairs"], default="native", nargs="?")
    p.add_argument("--lead", type=int, nargs="+", default=LEADS)
    p.add_argument("--common", action="store_true")
    p.add_argument("--zeros", action="store_true")
    p.add_argument("--block", type=int, default=14)
    p.add_argument("--pairs", nargs="*", default=[])
    args = p.parse_args()
    {"native": native, "table": table, "pairs": pairs}[args.what](args)
