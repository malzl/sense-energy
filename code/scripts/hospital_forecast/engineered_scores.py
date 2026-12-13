"""Common scheduled site targets and paired uncertainty for the feature and calibration replay."""

import numpy as np
import pandas as pd
from design import positions
from horizon_design import LEADS, at_lead
from uncertainty import prob_stats


class SitePanel:
    """One vote per site for demand-normalized scores; jointly resample 14-day date blocks."""

    def __init__(self, test, a, *, selection=None):
        target, valid = positions(test)
        y = a["y"][target, test.j.to_numpy()[:, None]]
        eligible = np.logical_and.reduce([at_lead(test, a, h).eligible.to_numpy() for h in LEADS])
        use = test.scheduled.to_numpy()[:, None] if selection is None else np.asarray(selection)
        if use.ndim == 1:
            use = use[:, None]
        self.mask = valid & eligible[:, None] & np.isfinite(y) & use
        row = np.where(self.mask)[0]
        self.y = y[self.mask].astype("float64")
        if not len(row):
            raise ValueError("No observed readings in this group")
        self.site, self.names = pd.factorize(test.site.iloc[row], sort=True)
        day = test.day.iloc[row]
        block, labels = pd.factorize((day - day.min()).dt.days // 14, sort=True)
        self.nb, self.ns = len(labels), len(self.names)
        self.cell = block * self.ns + self.site
        self.n = self.collect(np.ones(len(row)))
        self.total = self.collect(self.y)
        self.dates = day.nunique()
        self.draws = np.random.default_rng(413).multinomial(
            self.nb, np.full(self.nb, 1 / self.nb), size=999
        )
        self.active = self.total.sum(0) > 0
        norms = self.draws @ self.total[:, self.active]
        self.keep = (norms > 0).all(axis=1)
        self.norms = norms[self.keep]

    def collect(self, v):
        return np.bincount(self.cell, weights=v, minlength=self.nb * self.ns).reshape(
            self.nb, self.ns
        )

    def estimate(self, name, cells):
        if name in {"site_nmae", "site_ncrps", "site_bias"}:
            return 100 * np.mean(cells.sum(0)[self.active] / self.total.sum(0)[self.active])
        factor = 100 if name.startswith(("coverage", "above", "below")) else 1
        return factor * cells.sum() / self.n.sum()

    def evaluate(self, q):
        if q.shape != (*self.mask.shape, 13):
            raise ValueError(f"Expected quantiles matching the whole test manifest, got {q.shape}")
        q = q[self.mask]
        if not np.isfinite(q).all() or np.any(np.diff(q, axis=-1) < 0):
            raise ValueError("Missing or crossed quantiles on the evaluation set")
        error = q[:, 6] - self.y
        prob = prob_stats(q, self.y)
        stats = {
            "site_nmae": abs(error),
            "site_bias": error,
            "site_ncrps": prob["crps"],
            "crps_kwh": prob["crps"],
        }
        for level in (50, 80, 90):
            stats[f"coverage{level}"] = prob[f"coverage{level}"]
            stats[f"width{level}_kwh"] = prob[f"width{level}"]
        stats.update(below80=prob["below80"], above80=prob["above80"])
        blocks = {name: self.collect(v) for name, v in stats.items()}
        return dict(
            rows=len(self.y),
            dates=self.dates,
            sites=int(self.active.sum()),
            **{name: self.estimate(name, c) for name, c in blocks.items()},
        ), blocks

    def compare(self, blocks, ref_blocks):
        results = []
        for name, grid in blocks.items():
            diff = grid - ref_blocks[name]
            if name in {"site_nmae", "site_ncrps", "site_bias"}:
                boots = 100 * ((self.draws[self.keep] @ diff[:, self.active]) / self.norms).mean(
                    axis=1
                )
            else:
                factor = 100 if name.startswith(("coverage", "above", "below")) else 1
                boots = factor * (self.draws @ diff.sum(1)) / (self.draws @ self.n.sum(1))
            lo, hi = (
                np.quantile(boots, [0.025, 0.975])
                if self.nb >= 4 and len(boots) >= 2
                else (np.nan, np.nan)
            )
            results.append(
                dict(
                    metric=name,
                    change=self.estimate(name, diff),
                    lo=lo,
                    hi=hi,
                    blocks=self.nb,
                    bootstrap_draws=len(boots),
                    dates=self.dates,
                )
            )
        return results
