"""Measure the information in a site's last observed week, keeping its calendar profile fixed."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "code/scripts/hospital_forecast"))
from design import DATES, load, positions  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import LEADS, TZ, at_lead, path_for  # noqa: E402
from spatial import LEVELS  # noqa: E402
from uncertainty import prob_stats  # noqa: E402


def training_profile(arrays, names, study):
    local = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    day = local.tz_localize(None).normalize()
    trained = (day >= DATES[study][0]) & (day <= DATES[study][1])
    slot = np.asarray(local.weekday * 48 + local.hour * 2 + local.minute // 30)
    frame = pd.DataFrame(arrays["y"][trained], index=local[trained], columns=names)
    quantiles = np.stack(
        [np.nanquantile(frame.to_numpy()[slot[trained] == k], LEVELS, axis=0).T for k in range(336)]
    )
    if not np.isfinite(quantiles).all():
        raise ValueError("A training site/weekly slot has no observations")
    weeks = frame.resample("W-SUN")
    # Include full local calendar weeks with >=85% original observations at the site.
    expected = pd.Series(1, index=local).resample("W-SUN").sum()
    recorded = weeks.count()
    full = expected.reindex(recorded.index)
    count_all = pd.Series(1, index=frame.index).resample("W-SUN").sum()
    weekly = weeks.mean().where(recorded.ge(0.85 * full, axis=0))
    weekly.loc[count_all != full] = np.nan
    variation = 100 * weekly.diff().abs().median() / weekly.median()
    return slot, quantiles, frame.mean().to_numpy(), variation, weekly.diff().count()


def updated_level(arrays, keys, lead, slot, template, train_mean):
    frame = at_lead(keys, arrays, lead)
    cutoffs, inverse = np.unique(frame["last"], return_inverse=True)
    offsets = np.arange(-335, 1)
    own, other, counts = [], [], []
    for end in cutoffs:
        ii = end + offsets
        y = arrays["y"][ii]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            shift = np.nanmedian(y - template[slot[ii], :, 6], axis=0)
        valid = (np.isfinite(y).sum(axis=0) >= 0.80 * len(ii)) & np.isfinite(y[-48:]).any(axis=0)
        shift[~valid] = np.nan
        donors = np.broadcast_to(shift / train_mean, (len(shift), len(shift))).copy()
        np.fill_diagonal(donors, np.nan)
        own.append(shift)
        other.append(np.nanmedian(donors, axis=1) * train_mean)
        counts.append(np.isfinite(donors).sum(axis=1))
    j = keys.j.to_numpy()
    return np.array(own)[inverse, j], np.array(other)[inverse, j], np.array(counts)[inverse, j]


def run(study):
    out, keys, arrays = load(study)
    roster = pd.read_csv(out / "roster.csv").set_index("site")
    names = keys[["site", "j"]].drop_duplicates().sort_values("j")
    np.testing.assert_array_equal(names.j, np.arange(len(names)))
    names = names.site.tolist()
    slot, template, mean, variation, valid_pairs = training_profile(arrays, names, study)
    test = keys[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    target, _ = positions(test)
    row, col = np.where(panel.mask)
    j = test.j.to_numpy()[row]
    base = template[slot[target[row, col]], j]
    names_eval = list(panel.names)
    groups = pd.qcut(variation.reindex(names_eval), 3, labels=["low", "middle", "high"])
    masks = {
        "all": np.ones(panel.ns, dtype=bool),
        **{g: groups.eq(g).to_numpy() for g in groups.cat.categories},
    }
    scores, coverage = {}, {}
    counts = []

    def evaluate(key, q):
        assert np.isfinite(q).all()
        stats = prob_stats(q, panel.y)
        scores[key] = panel.collect(stats["crps"])
        coverage[key] = panel.collect(stats["coverage80"])

    evaluate("fixed weekly profile", base)
    for h in LEADS:
        own, other, n = updated_level(arrays, test, h, slot, template, mean)
        evaluate(f"own D{h}", np.maximum(0, base + own[row, None]))
        counts.append(n[row].min())
        if h == 1:
            evaluate("other-site D1", np.maximum(0, base + other[row, None]))
        evaluate(
            f"Chronos D{h}", np.load(path_for(out, "chronos2_load", h), mmap_mode="r")[panel.mask]
        )

    rows = []
    trust = roster.loc[names_eval, "organisation_name"].to_numpy()
    for g, use in masks.items():
        total = panel.total[:, use]
        draws = panel.draws[(panel.draws @ total > 0).all(axis=1)]
        for model, crps in scores.items():
            ref = "Chronos D14" if model.startswith("Chronos") else "fixed weekly profile"
            changes = crps[:, use] - scores[ref][:, use]
            estimate = (100 * crps[:, use].sum(0) / total.sum(0)).mean()
            boots = 100 * ((draws @ changes) / (draws @ total)).mean(axis=1)
            rows.append(
                dict(
                    study=study,
                    group=g,
                    model=model,
                    reference=ref,
                    sites=use.sum(),
                    trusts=len(np.unique(trust[use])),
                    rows=int(panel.n[:, use].sum()),
                    dates=panel.dates,
                    weekly_change_min=variation.reindex(names_eval)[use].min(),
                    weekly_change_max=variation.reindex(names_eval)[use].max(),
                    weekly_change_median=variation.reindex(names_eval)[use].median(),
                    min_training_pairs=valid_pairs.reindex(names_eval)[use].min(),
                    min_d1_donors=counts[0],
                    ncrps=estimate,
                    coverage80=100 * coverage[model][:, use].sum() / panel.n[:, use].sum(),
                    change=(100 * changes.sum(0) / total.sum(0)).mean(),
                    lo=np.quantile(boots, 0.025),
                    hi=np.quantile(boots, 0.975),
                )
            )
    for model, ref in [("own D1", "other-site D1"), ("own D1", "own D14")]:
        difference = scores[model] - scores[ref]
        values = 100 * difference.sum(0) / panel.total.sum(0)
        boots = 100 * ((panel.draws[panel.keep] @ difference) / panel.norms).mean(axis=1)
        rows.append(
            dict(
                study=study,
                group="paired",
                model=model,
                reference=ref,
                sites=panel.ns,
                dates=panel.dates,
                rows=int(panel.n.sum()),
                trusts=len(np.unique(trust)),
                change=values.mean(),
                lo=np.quantile(boots, 0.025),
                hi=np.quantile(boots, 0.975),
            )
        )
    before = 100 * scores["Chronos D14"].sum(0) / panel.total.sum(0)
    after = 100 * scores["Chronos D1"].sum(0) / panel.total.sum(0)
    skill = pd.read_csv(out / "horizons/per_site.csv")
    archived = skill.query("model=='chronos2_load' and lead==1").set_index("site")
    np.testing.assert_allclose(after, archived.loc[names_eval, "site_ncrps"], rtol=1e-6)
    variation_eval = variation.reindex(names_eval).to_numpy()
    delta = before - after
    without = [
        spearmanr(variation_eval[trust != t], delta[trust != t]).statistic for t in np.unique(trust)
    ]
    groupdiff = scores["Chronos D14"] - scores["Chronos D1"]
    common_draw = panel.draws[panel.keep]
    estimate = 100 * (common_draw @ groupdiff) / (common_draw @ panel.total)
    diff = estimate[:, masks["high"]].mean(1) - estimate[:, masks["low"]].mean(1)
    robustness = dict(
        study=study,
        rank_r=spearmanr(variation_eval, delta).statistic,
        relative_rank_r=spearmanr(variation_eval, delta / before).statistic,
        drop_trust_r_min=min(without),
        drop_trust_r_max=max(without),
        high_minus_low_gap=delta[masks["high"]].mean() - delta[masks["low"]].mean(),
        gap_lo=np.quantile(diff, 0.025),
        gap_hi=np.quantile(diff, 0.975),
    )
    return rows, robustness


if __name__ == "__main__":
    results, roster_checks = [], []
    for name in ("main", "mobility"):
        records, check = run(name)
        results.extend(records)
        roster_checks.append(check)
    pd.DataFrame(results).to_csv(HERE / "temporal_summary.csv", index=False)
    pd.DataFrame(roster_checks).to_csv(HERE / "temporal_robustness.csv", index=False)
