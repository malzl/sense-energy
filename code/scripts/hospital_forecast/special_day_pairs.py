"""Paired model comparisons within each day class on the archived hospital panel."""

from itertools import chain

import numpy as np
import pandas as pd
from design import DATES, OUT
from special_day_calendar import calendar_for
from special_day_scores import CORE, groups_for

# Equal-site metrics use demand as the denominator. Coverage pools all observed slots.
METRICS = {
    "site_ncrps": "crps_sum",
    "site_nmae": "abs_error_sum",
    "site_bias": "error_sum",
    "coverage80": "cover80_sum",
}


def run(study):
    dest = OUT / study / "special_days"
    data = pd.read_parquet(dest / "site_days.parquet")
    cal = calendar_for(study)
    anchor = pd.Timestamp(DATES[study][4])
    records = []
    pairs = [(m, "chronos2_load") for m in sorted(CORE - {"chronos2_load"})]
    pairs.append(("lgb_q_calendar", "lgb_q_load"))
    for h, sub in data.groupby("lead"):
        cols = list(METRICS.values())
        frames = {
            m: f.set_index(["day", "site"], verify_integrity=True).sort_index()
            for m, f in sub.groupby("model")
        }
        meta = frames["chronos2_load"][["rows", "actual_sum", "scheduled"]]
        for f in frames.values():
            pd.testing.assert_frame_equal(meta, f[meta.columns])
        day = meta.index.get_level_values("day")
        site = meta.index.get_level_values("site")
        for scope, sched in [
            ("all observed dates", np.ones(len(day), bool)),
            ("regular schedule", meta.scheduled),
        ]:
            for dim, label, take in chain(
                [("all", "all", np.ones(len(cal), bool))], groups_for(cal)
            ):
                if dim not in {
                    "all",
                    "calendar_class",
                    "calendar_kind",
                    "normal_context",
                    "normal_weekpart",
                    "proximity_band",
                }:
                    continue
                keep = sched & day.isin(cal.day[take])
                if not keep.any():
                    continue
                d = day[keep]
                site_ix, sites = pd.factorize(site[keep], sort=True)
                b, block_names = pd.factorize((d - anchor).days // 14, sort=True)
                n_blocks, n_sites = len(block_names), len(sites)
                cell = b * n_sites + site_ix

                def totals(v, cell=cell, n_blocks=n_blocks, n_sites=n_sites):
                    return np.bincount(cell, weights=v, minlength=n_blocks * n_sites).reshape(
                        n_blocks, n_sites
                    )

                actual = totals(meta.actual_sum[keep])
                count = totals(meta.rows[keep]).sum(axis=1)
                active = actual.sum(axis=0) > 0
                actual = actual[:, active]
                if not actual.size:
                    continue
                w = np.random.default_rng(413).multinomial(
                    n_blocks, np.full(n_blocks, 1 / n_blocks), size=999
                )
                boot_den = w @ actual
                complete = (boot_den > 0).all(axis=1)
                n = meta.rows[keep].sum()
                stored = {}
                for m, f in frames.items():
                    stored[m] = {c: totals(f.loc[keep, c].to_numpy()) for c in cols}
                for model, ref in pairs:
                    for metric, c in METRICS.items():
                        change = stored[model][c] - stored[ref][c]
                        if metric == "coverage80":
                            estimate = 100 * change.sum() / n
                            draws = 100 * (w @ change.sum(axis=1)) / (w @ count)
                        else:
                            estimate = 100 * np.mean(
                                change[:, active].sum(axis=0) / actual.sum(axis=0)
                            )
                            draws = 100 * np.mean(
                                (w[complete] @ change[:, active]) / boot_den[complete], axis=1
                            )
                        # Four occupied date blocks and 100 usable replicates are
                        # required for reported percentile intervals on sparse groups.
                        lo, hi = (
                            np.quantile(draws, [0.025, 0.975])
                            if n_blocks >= 4 and len(draws) >= 100
                            else (np.nan, np.nan)
                        )
                        records.append(
                            dict(
                                study=study,
                                lead=h,
                                model=model,
                                reference=ref,
                                scope=scope,
                                dimension=dim,
                                group=label,
                                metric=metric,
                                change_pp=estimate,
                                lo=lo,
                                hi=hi,
                                blocks14=n_blocks,
                                bootstrap_draws=len(draws) if n_blocks >= 4 else 0,
                                dates=d.nunique(),
                                rows=n,
                                sites=len(sites),
                            )
                        )
    target = dest / "paired.csv"
    temp = target.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(temp, index=False)
    temp.replace(target)


if __name__ == "__main__":
    for study in DATES:
        run(study)
