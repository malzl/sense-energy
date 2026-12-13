"""Day-ahead trust peak magnitude on the published 433 complete trust-days.

Run 'infer' in the Chronos-3 environment, then 'score' in the study environment.
The model receives the sum of the same hospitals' 672 pre-issue readings. The
aggregation head takes the maximum over the target local day only.
"""

import argparse

import numpy as np
import pandas as pd
from horizon_design import LEADS, TZ, at_lead
from windows import LENGTH, OUT

OUT = OUT / "main"
DEST = OUT / "chronos3"
LEVEL_COLUMNS = [f"q{p:02d}" for p in (5, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 95)]
METRICS = ["peak_crps_kwh", "peak_ncrps", "peak_coverage80", "peak_width80_kwh"]


def reference():
    joint = pd.read_csv(OUT / "horizons/trust_days.csv", parse_dates=["day"]).query(
        "model == 'chronos2_load' and pool == 'trust' and method == 'empirical' and lead == 1"
    )
    if (len(joint), joint.group.nunique(), joint.day.nunique()) != (433, 12, 69):
        raise ValueError("The published trust peak benchmark requires 433 trust-days.")
    if joint.duplicated(["group", "day"]).any():
        raise ValueError("Duplicate trust-day in archived benchmark.")
    return joint.reset_index(drop=True)


def inputs(joint, context=LENGTH):
    roster = pd.read_csv(OUT / "roster.csv")
    keys = pd.read_parquet(OUT / "issues.parquet").query("split == 'test' and scheduled")
    site_codes = keys[["j", "site"]].drop_duplicates().set_index("j", verify_integrity=True)
    np.testing.assert_array_equal(site_codes.site.sort_index(), roster.site)
    with np.load(OUT / "panel.npz") as archive:
        arrays = {key: archive[key] for key in ("utc", "y", "hist")}
    eligible = np.logical_and.reduce([at_lead(keys, arrays, h).eligible.to_numpy() for h in LEADS])
    origins = at_lead(keys.loc[eligible], arrays, 1).set_index(["day", "j"], verify_integrity=True)
    by_trust = roster.groupby("organisation_name").indices
    histories, cases = [], []
    for row in joint.itertuples(index=False):
        sites = by_trust[row.group]
        # The joint benchmark uses all roster sites within the trust. Confirm every
        # component was eligible and had a complete set of 48 original target readings.
        index = pd.MultiIndex.from_product([[row.day], sites], names=["day", "j"])
        slots = origins.loc[index, ["first", "last", "n"]].drop_duplicates()
        if len(slots) != 1 or len(sites) != row.sites:
            raise ValueError("Site roster or forecast times differ from the benchmark.")
        first, last, count = slots.iloc[0]
        if count != 48 or last < context - 1 or first <= last:
            raise ValueError("Invalid local forecast window.")
        actual = arrays["y"][first : first + count, sites].sum(axis=1, dtype="float64").max()
        np.testing.assert_allclose(actual, row.peak_actual_kwh, rtol=0, atol=1e-8)
        history = arrays["hist"][last - context + 1 : last + 1, sites].sum(axis=1, dtype="float64")
        histories.append(history.astype("float32"))
        start = first - last - 1
        cases.append((row.group, row.day, len(sites), actual, start, start + count))
    cases = pd.DataFrame(
        cases, columns=["group", "day", "sites", "peak_actual_kwh", "start_step", "stop_step"]
    )
    return np.stack(histories), cases


def infer():
    import torch
    from chronos import Chronos3Pipeline
    from chronos3_forecast import MODEL_ID, REVISION
    from foundation import LEVELS

    history, cases = inputs(reference())
    model = Chronos3Pipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=True,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    predicted = np.empty((len(cases), len(LEVELS)), dtype=np.float32)
    for (start, stop), idx in cases.groupby(["start_step", "stop_step"]).indices.items():
        with torch.inference_mode():
            outputs, _ = model.predict_quantiles(
                history[idx, None, :],
                prediction_length=int(stop),
                quantile_levels=LEVELS,
                aggregation="max",
                aggregation_indices=list(range(start, stop)),
                context_length=LENGTH,
                cross_learning=False,
                batch_size=64,
            )
        values = torch.stack([x[0, 0] for x in outputs]).float().cpu().numpy()
        if values.shape != (len(idx), len(LEVELS)) or not np.isfinite(values).all():
            raise ValueError("Invalid aggregate quantiles.")
        predicted[idx] = np.maximum(0, np.sort(values, axis=-1))
    cases[LEVEL_COLUMNS] = predicted
    DEST.mkdir(parents=True, exist_ok=True)
    tmp = DEST / "trust_peak_d01.tmp.parquet"
    cases.to_parquet(tmp, index=False)
    tmp.replace(DEST / "trust_peak_d01.parquet")


def scored_direct(cases=None):
    from copula import MEMBERS, grids
    from copula_scores import _scalar_scores
    from design import DATES

    direct = pd.read_parquet(DEST / "trust_peak_d01.parquet") if cases is None else cases.copy()
    roster = pd.read_csv(OUT / "roster.csv")
    with np.load(OUT / "panel.npz") as archive:
        local = pd.to_datetime(archive["utc"], unit="ns", utc=True).tz_convert(TZ)
        day = local.tz_localize(None).normalize()
        fit = (day >= DATES["main"][0]) & (day <= DATES["main"][1])
        site_means = np.nanmean(archive["y"][fit], axis=0, dtype="float64")
    trust_scales = pd.Series(site_means).groupby(roster.organisation_name).sum()
    direct["site_scale_sum_kwh"] = direct.group.map(trust_scales)
    # Match the published empirical score estimator, number of members, 13-quantile
    # grid, interpolation and flat tails. Here every member is already a peak.
    peak_draws = grids(direct[LEVEL_COLUMNS].to_numpy(), MEMBERS)
    scalars = pd.DataFrame(
        [
            _scalar_scores(draw, y, "peak")
            for draw, y in zip(peak_draws.T, direct.peak_actual_kwh, strict=True)
        ]
    )
    direct = direct.join(scalars)
    direct["peak_ncrps"] = 100 * direct.peak_crps_kwh / direct.site_scale_sum_kwh
    return direct


def score():
    from design import DATES
    from horizon_comparisons import intervals, paired

    direct = scored_direct()
    joint = reference()
    diff = paired(direct, joint, METRICS, ["peak_actual_kwh", "sites", "site_scale_sum_kwh"])
    if len(diff) != len(joint) or len(diff) != len(direct):
        raise ValueError("Both models must cover exactly the same trust-days.")
    result = intervals(diff, pd.Timestamp(DATES["main"][4]), 14, True, "all_dates_14d")
    for name, frame in (("chronos3_direct", direct), ("chronos2_joint", joint)):
        means = frame.groupby("group")[METRICS].mean().mean()
        means["peak_coverage80"] *= 100
        result[name] = result.metric.map(means)
    np.testing.assert_allclose(result.chronos3_direct - result.chronos2_joint, result.change)
    tmp = DEST / "trust_peak_scores.tmp.csv"
    result.to_csv(tmp, index=False)
    tmp.replace(DEST / "trust_peak_scores.csv")
    print(
        result[["metric", "chronos3_direct", "chronos2_joint", "change", "lo", "hi"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["infer", "score"])
    args = parser.parse_args()
    if args.stage == "infer":
        infer()
    else:
        score()
