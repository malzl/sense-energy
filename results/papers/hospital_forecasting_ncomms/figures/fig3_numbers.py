"""Numbers behind Figure 3 and Table 2 that the text may quote; writes ``fig3_numbers_data.csv``.

No plot. All values are on the 239,703 common test readings (77 sites, 69 dates).

paired      model minus reference, site-scaled CRPS or MAE (points), with the 95% interval from 999
            joint draws of the 25 date blocks of 14 days, and the number of sites (of 77) where the
            model has the lower loss. Comparisons that the archived ``paired.csv`` holds are
            reproduced exactly (asserted); the others are new, from the same archived block sums.
skill       100 x (1 - score of the model / score of the reference), from the scorecard.
coverage    share of readings inside the 80% interval (limits included), from the scorecard.
sites       spread of the site-scaled CRPS over the 77 sites, one day ahead (panel c).
recalibration  Chronos-3 Large with relabelled percentiles against the issued forecast
            (``calibration/scores.csv`` and ``paired.csv``, all 69 dates).
"""

import _fig3 as F
import _paper as P
import numpy as np
import pandas as pd

LARGE, TREE = "large_c32768", "lgb_q_calendar"
# (model, reference): the rungs of the ladder and the comparisons named in the text.
PAIRS = [
    ("seasonal_ema", "weekly_persistence"),
    ("seasonal_sarima", "weekly_persistence"),
    ("lear", "weekly_persistence"),
    ("lgb_q_load", "lear"),
    (TREE, "lear"),
    (TREE, "lgb_q_load"),
    ("chronos2_c8192", TREE),
    ("t0gamma_all_history", TREE),
    ("timestral_c32768", TREE),
    (LARGE, TREE),
    (LARGE, "chronos2_c8192"),
    (LARGE, "t0gamma_all_history"),
    (LARGE, "timestral_c32768"),
    ("chronos3_c32768", LARGE),
    (LARGE, "weekly_persistence"),
]
HISTORY = [
    ("chronos2_c8192", "chronos2_c672"),
    ("t0gamma_all_history", "t0gamma_c672"),
    ("timestral_c32768", "timestral_c672"),
    ("chronos3_c32768", "chronos3_c672"),
    (LARGE, "large_c672"),
]
NAMES = {
    **{m: v[0] for m, v in P.MODELS.items()},
    "chronos2_c672": "Chronos-2, 672 half-hours",
    "t0gamma_c672": "T0-gamma, 672 half-hours",
    "timestral_c672": "Timestral, 672 half-hours",
    "chronos3_c672": "Chronos-3 Base, 672 half-hours",
    "large_c672": "Chronos-3 Large, 672 half-hours",
}
METRICS = {"site_ncrps": "site-scaled CRPS", "site_nmae": "site-scaled MAE"}


def paired_rows(pairs, group, leads):
    archive = pd.read_csv(P.SCORES / "paired.csv").set_index(
        ["model", "reference", "lead", "metric"]
    )
    rows = []
    for model, reference in pairs:
        for lead in leads:
            for metric, label in METRICS.items():
                r = F.paired(model, reference, lead, metric)
                source = "new, from the archived block sums"
                for sign, key in (
                    (1, (model, reference, lead, metric)),
                    (-1, (reference, model, lead, metric)),
                ):
                    if key in archive.index:
                        old = archive.loc[key]
                        expect = sorted([sign * old.lo, sign * old.hi])
                        assert np.allclose(
                            [r["change"], r["lo"], r["hi"]], [sign * old.change, *expect], atol=1e-9
                        )
                        source = "paired.csv"
                rows.append(
                    dict(
                        group=group,
                        quantity=f"{label}, model minus reference",
                        unit="points",
                        model=NAMES[model],
                        reference=NAMES[reference],
                        lead_days=lead,
                        value=r["change"],
                        lo95=r["lo"],
                        hi95=r["hi"],
                        sites_model_better=r["sites_with_lower_loss"],
                        source=source,
                    )
                )
    return rows


def main():
    scores = P.scores().set_index(["model", "lead"])
    card = F.scorecard().set_index(["model", "lead"])
    rows = paired_rows(PAIRS, "paired", (1, 14))
    rows += paired_rows(HISTORY, "history: longest minus 672 half-hours", P.LEADS)
    for reference in ("last_reading", "climatology", "weekly_persistence"):
        for lead in P.LEADS:
            for metric, label in METRICS.items():
                skill = 100 * (
                    1 - card.loc[(LARGE, lead), metric] / card.loc[(reference, lead), metric]
                )
                rows.append(
                    dict(
                        group="skill",
                        quantity=f"{label} skill",
                        unit="%",
                        model=NAMES[LARGE],
                        reference=NAMES[reference],
                        lead_days=lead,
                        value=skill,
                        source="scores.csv",
                    )
                )
    for model in P.MODELS:
        for lead in P.LEADS:
            skill = 100 * (
                1
                - card.loc[(model, lead), "site_ncrps"]
                / card.loc[("weekly_persistence", lead), "site_ncrps"]
            )
            rows.append(
                dict(
                    group="skill",
                    quantity="site-scaled CRPS skill",
                    unit="%",
                    model=NAMES[model],
                    reference=NAMES["weekly_persistence"],
                    lead_days=lead,
                    value=skill,
                    source="scores.csv",
                )
            )
            rows.append(
                dict(
                    group="coverage",
                    quantity="coverage of the 80% interval",
                    unit="% of readings",
                    model=NAMES[model],
                    lead_days=lead,
                    value=card.loc[(model, lead), "coverage80"],
                    source="scores.csv",
                )
            )
    for _, short in HISTORY:
        for lead in P.LEADS:
            for column, quantity, unit in (
                ("site_ncrps", "site-scaled CRPS", "% of site demand"),
                ("coverage80", "coverage of the 80% interval", "% of readings"),
            ):
                rows.append(
                    dict(
                        group="history: scores with 672 half-hours",
                        quantity=quantity,
                        unit=unit,
                        model=NAMES[short],
                        lead_days=lead,
                        value=scores.loc[(short, lead), column],
                        source="scores.csv",
                    )
                )
    for model in P.MODELS:
        v = F.site_scores(model, 1)
        for name, value in (
            ("mean", v.mean()),
            ("median", np.median(v)),
            ("lower quartile", np.quantile(v, 0.25)),
            ("upper quartile", np.quantile(v, 0.75)),
            ("5th percentile", np.quantile(v, 0.05)),
            ("95th percentile", np.quantile(v, 0.95)),
            ("minimum", v.min()),
            ("maximum", v.max()),
        ):
            rows.append(
                dict(
                    group="sites",
                    unit="% of site demand",
                    model=NAMES[model],
                    quantity=f"site-scaled CRPS over the 77 sites, {name}",
                    lead_days=1,
                    value=value,
                    source="block sums of the scorecard",
                )
            )
    cal = pd.read_csv(P.STUDY / "calibration/scores.csv").query("subset == 'all'")
    pairs = pd.read_csv(P.STUDY / "calibration/paired.csv").query(
        "subset == 'all' and model == 'levels' and reference == 'raw'"
    )
    names = {"raw": "Chronos-3 Large, issued", "levels": "Chronos-3 Large, recalibrated"}
    for lead in P.LEADS:
        for model, name in names.items():
            r = cal[cal.lead.eq(lead) & cal.model.eq(model)].iloc[0]
            for column, quantity, unit in (
                ("site_ncrps", "site-scaled CRPS", "% of site demand"),
                ("coverage80", "coverage of the 80% interval", "% of readings"),
                ("width80_kwh", "mean width of the 80% interval", "kWh"),
            ):
                rows.append(
                    dict(
                        group="recalibration",
                        quantity=quantity,
                        unit=unit,
                        model=name,
                        lead_days=lead,
                        value=r[column],
                        source="calibration/scores.csv",
                    )
                )
        for metric, quantity in (
            ("site_ncrps", "site-scaled CRPS, model minus reference"),
            ("coverage80", "coverage of the 80% interval, model minus reference"),
        ):
            r = pairs[pairs.lead.eq(lead) & pairs.metric.eq(metric)].iloc[0]
            rows.append(
                dict(
                    group="recalibration",
                    quantity=quantity,
                    unit="points",
                    model=names["levels"],
                    reference=names["raw"],
                    lead_days=lead,
                    value=r.change,
                    lo95=r.lo,
                    hi95=r.hi,
                    source="calibration/paired.csv",
                )
            )
    table = pd.DataFrame(rows)[
        [
            "group",
            "quantity",
            "model",
            "reference",
            "lead_days",
            "value",
            "lo95",
            "hi95",
            "unit",
            "sites_model_better",
            "source",
        ]
    ]
    table["sites_model_better"] = table.sites_model_better.astype("Int64")
    path = P.FIG / "fig3_numbers_data.csv"
    table.round(4).to_csv(path, index=False)
    print("data ", path, len(table), "rows")


if __name__ == "__main__":
    main()
