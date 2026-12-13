"""Figure 2 and Table 1, step 1: score every forecast file that exists and freeze the tables.

Scores each forecast key of ``_fig2.MODELS`` that has a file at a lead with the v2 scorer
(``score.test_cases`` and ``score.Panel``: every eligible test case, original half-hours only,
clock-change days masked), and writes to ``figures/fig2_scores/``:

- ``summary.csv``: one row per (lead, model): ``Panel.summary`` (site-scaled WIS, CRPS, MAE of
  the median, bias, 0.90 pinball loss in %; 80% coverage in %; 80% width and WIS in kWh; WIS with
  trusts weighted equally; scored half-hours, sites, days);
- ``sites.csv``: per (lead, model, site) the site's mean WIS / training-period mean import (%),
  i.e. the terms whose equal-site mean is the summary WIS (checked);
- ``pairs.csv``: ``Panel.paired`` (equal-site mean difference a - b in points, 95% interval from
  the 14-day block bootstrap, 3,999 draws, seed 413) for Chronos-3 Large against every other model
  at each lead and for the history contrasts of panel c;
- ``site_pairs.csv``: per site, Chronos-3 Large minus the long-history LightGBM (points), with a
  95% interval from the same block bootstrap draws applied to the site's own blocks;
- ``reliability.csv``: lead 1, per model and quantile level, the share of scored half-hours whose
  outcome lies at or below the quantile (%), pooled over half-hours (as the scorer's coverage) and
  as an equal-site mean, with a 95% block-bootstrap interval for the pooled share;
- ``manifest.json``: the files scored (time stamps, so later scripts can detect new forecasts),
  models missing at each lead, files not used, and the check against ``scores/scores.csv``.

No site code, name or trust is written (anonymous site index only). Runs in about 3 to 5 minutes.
"""

import json
import time

import _fig2 as F
import numpy as np
import pandas as pd

# History contrasts (a, b); scored at every lead where both files exist.
HISTORY_PAIRS = [
    ("large_c32768_none", "large_c8192_none"),
    ("large_c8192_none", "large_c672_none"),
    ("large_c32768_none", "large_c672_none"),
    ("large_c32768_none", "base_c32768_none"),
    ("large_c8192_none", "chronos2_c8192_none"),
    ("large_c672_none", "chronos2_c672_none"),
    ("chronos2_c8192_none", "chronos2_c672_none"),
    ("large_c8192_none", "lgb_long"),
    ("large_c672_none", "lgb_long"),
    ("base_c32768_none", "lgb_long"),
    ("chronos2_c8192_none", "lgb_long"),
    ("lgb_long", "lgb_meter"),
    ("lgb_long_refit", "lgb_long"),
    ("kde_holiday", "kde"),
]
CHECK_METRICS = ["wis", "crps", "ae", "bias", "cover80", "width80_kwh", "wis_kwh", "slots"]


def site_values(panel, v):
    """Per-site mean of slot values v divided by the site's scale, in % (the terms of
    ``Panel.scaled``, in the order of ``panel.sites``)."""
    scale = pd.Series(panel.scale).groupby(panel.site).first().reindex(panel.sites).to_numpy()
    return 100 * panel.site_means(v) / scale


def block_weights(n_blocks, draws, seed):
    """The multinomial block weights of ``Panel.paired`` (same generator, same call)."""
    return np.random.default_rng(seed).multinomial(
        n_blocks, np.full(n_blocks, 1 / n_blocks), size=draws
    )


def site_paired(panel, va, vb, draws, seed=413):
    """Per-site version of ``Panel.paired``: each site's mean scaled difference (a - b, points)
    and its 95% percentile interval under the same 14-day block draws (draws in which a site has
    no scored half-hour are skipped for that site)."""
    d = (va - vb) / panel.scale
    blocks = np.unique(panel.block)
    nb, ns = len(blocks), panel.sites.max() + 1
    cell = np.searchsorted(blocks, panel.block) * ns + panel.site
    s = np.bincount(cell, weights=d, minlength=nb * ns).reshape(nb, ns)[:, panel.sites]
    n = np.bincount(cell, minlength=nb * ns).reshape(nb, ns)[:, panel.sites]
    w = block_weights(nb, draws, seed)
    ss, nn = w @ s, w @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = np.where(nn > 0, ss / nn, np.nan)
    est = 100 * s.sum(0) / n.sum(0)
    lo, hi = 100 * np.nanquantile(boot, [0.025, 0.975], axis=0)
    return est, lo, hi, (nn > 0).sum(0), (n > 0).sum(0)


def reliability_rows(panel, q, key, levels, draws, seed=413):
    """Share (%) of scored half-hours with outcome <= each quantile level, pooled and equal-site,
    with a 95% interval for the pooled share from the 14-day block bootstrap."""
    qm = np.asarray(q)[panel.mask].astype("float64")
    below = panel.y[:, None] <= qm  # (slots, 13)
    blocks = np.unique(panel.block)
    bi = np.searchsorted(blocks, panel.block)
    n_b = np.bincount(bi, minlength=len(blocks)).astype(float)
    w = block_weights(len(blocks), draws, seed)
    out = []
    for k, level in enumerate(levels):
        s_b = np.bincount(bi, weights=below[:, k], minlength=len(blocks))
        boot = 100 * (w @ s_b) / (w @ n_b)
        out.append(
            dict(
                model=key,
                level=float(level),
                nominal_pct=100 * float(level),
                share_pct=100 * below[:, k].mean(),
                lo=float(np.quantile(boot, 0.025)),
                hi=float(np.quantile(boot, 0.975)),
                share_equal_site_pct=float(np.mean(100 * panel.site_means(below[:, k]))),
                slots=int(len(panel.y)),
            )
        )
    return out


def main():
    t0 = time.monotonic()
    common, score = F.v2()
    a, roster = common.load_panel()
    idx = F.site_index().set_index("j")
    F.SCORES.mkdir(exist_ok=True)
    rows, site_rows, pair_rows, site_pair_rows, rel_rows = [], [], [], [], []
    files, skipped, unused, missing, panels = {}, [], {}, {}, {}
    for lead in F.LEADS:
        cases = score.test_cases(lead)
        panel = score.Panel(cases, a, roster)
        panels[lead] = dict(
            cases=len(cases),
            slots=int(len(panel.y)),
            sites=int(len(panel.sites)),
            days=int(len(np.unique(panel.day))),
            first_day=str(pd.Timestamp(cases.day.min()).date()),
            last_day=str(pd.Timestamp(cases.day.max()).date()),
            blocks=int(len(np.unique(panel.block))),
        )
        unused[lead] = [m for m in score.available(lead) if m not in F.MODELS]
        missing[lead] = [k for k in F.MODEL_ORDER if not F.forecast_file(k, lead).exists()]
        wis = {}
        for key in F.MODEL_ORDER:
            path = F.forecast_file(key, lead)
            if not path.exists():
                continue
            stamp = path.stat()
            q = np.load(path)
            if len(q) != len(cases):
                skipped.append(dict(lead=lead, model=key, rows=len(q), cases=len(cases)))
                continue
            s, L = panel.summary(q)
            rows.append(dict(lead=lead, model=key, name=F.name(key, history=True), **s))
            files[f"d{lead:02d}/{key}"] = dict(
                mtime_ns=stamp.st_mtime_ns,
                modified_utc=pd.Timestamp(stamp.st_mtime_ns, unit="ns").strftime("%Y-%m-%d %H:%M"),
                bytes=stamp.st_size,
                cases=len(q),
            )
            per_site = site_values(panel, L["wis"])
            assert np.isclose(per_site.mean(), s["wis"], rtol=0, atol=1e-9)
            n_slots = np.bincount(panel.site, minlength=panel.sites.max() + 1)[panel.sites]
            for j, v, n in zip(panel.sites, per_site, n_slots, strict=True):
                site_rows.append(dict(lead=lead, model=key, site=idx.site[j], wis=v, slots=int(n)))
            wis[key] = L["wis"]
            if lead == 1:
                rel_rows += reliability_rows(panel, q, key, common.LEVELS, score.DRAWS)
            del q, L
            print(f"d{lead:02d} {key:<22} wis {s['wis']:6.3f}  ({time.monotonic() - t0:.0f}s)")

        specs = [(F.REFERENCE, k) for k in F.MODEL_ORDER if k != F.REFERENCE] + HISTORY_PAIRS
        for ka, kb in dict.fromkeys(specs):
            if ka in wis and kb in wis:
                r = panel.paired(wis[ka], wis[kb])
                pair_rows.append(dict(lead=lead, a=ka, b=kb, block_days=14, **r))
        if F.REFERENCE in wis and F.SITE_RIVAL in wis:
            est, lo, hi, draws_ok, blocks = site_paired(
                panel, wis[F.REFERENCE], wis[F.SITE_RIVAL], score.DRAWS
            )
            overall = panel.paired(wis[F.REFERENCE], wis[F.SITE_RIVAL])
            assert np.isclose(est.mean(), overall["change"], rtol=0, atol=1e-9)
            for j, e, lo_, hi_, ok, nb in zip(
                panel.sites, est, lo, hi, draws_ok, blocks, strict=True
            ):
                site_pair_rows.append(
                    dict(
                        lead=lead,
                        a=F.REFERENCE,
                        b=F.SITE_RIVAL,
                        site=idx.site[j],
                        group=idx.group[j],
                        use=idx.use[j],
                        change=e,
                        lo=lo_,
                        hi=hi_,
                        blocks_with_data=int(nb),
                        draws_used=int(ok),
                    )
                )

    summary = pd.DataFrame(rows)
    summary.to_csv(F.SCORES / "summary.csv", index=False)
    pd.DataFrame(site_rows).to_csv(F.SCORES / "sites.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(F.SCORES / "pairs.csv", index=False)
    pd.DataFrame(site_pair_rows).to_csv(F.SCORES / "site_pairs.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(F.SCORES / "reliability.csv", index=False)

    # Check against the experiment's own score table (written by score.py table).
    check = {"source": "results/experiments/hospital_forecast_v2/scores/scores.csv"}
    ref_path = common.OUT / "scores" / "scores.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        both = summary.merge(ref, on=["lead", "model"], suffixes=("", "_ref"))
        diffs = {m: float((both[m] - both[f"{m}_ref"]).abs().max()) for m in CHECK_METRICS}
        check.update(
            rows_compared=int(len(both)),
            max_abs_difference=diffs,
            identical=bool(max(diffs.values()) < 1e-9) if len(both) else None,
            not_in_scores_csv=[
                f"d{r.lead:02d}/{r.model}"
                for r in summary.merge(ref[["lead", "model"]], how="left", indicator=True)
                .query("_merge == 'left_only'")
                .itertuples()
            ],
            scores_csv_modified_utc=pd.Timestamp(ref_path.stat().st_mtime_ns, unit="ns").strftime(
                "%Y-%m-%d %H:%M"
            ),
        )
    manifest = dict(
        written_utc=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"),
        panels={f"d{k:02d}": v for k, v in panels.items()},
        files=files,
        missing={f"d{k:02d}": v for k, v in missing.items()},
        skipped_wrong_length=skipped,
        files_not_used={f"d{k:02d}": v for k, v in unused.items()},
        check_against_scores_csv=check,
    )
    (F.SCORES / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(check, indent=1))
    print("missing:", json.dumps(manifest["missing"]))
    print("wrote", F.SCORES, f"in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
