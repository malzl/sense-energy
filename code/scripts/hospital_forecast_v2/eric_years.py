"""ERIC in three returns: the boundary screen per year, the 39-site check and CHP generation.

    OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/eric_years.py

Screen per return (rule of ``sensitivity.eric_screen``, applied to each financial year April to
March): metered import = mean original reading x days in the year; a site passes when meter
coverage in the year is at least 0.8 and the ratio of metered import to the return's electricity
consumption (``elec_kwh``: the sum of the consumed-electricity components, defined alike in all
three returns) lies in [0.65, 1.5]. Returns: 2023/24 (the screen of the main analysis; its flags
must equal sensitivity/eric_screen.csv), 2024/25 and 2025/26. "eric39" = the sites that pass in all
three returns.

CHP generation behind the meter (returns 2024/25 and 2025/26, which report the electrical output
of on-site CHP units). The consumed-electricity components of the returns leave out the CHP
output (output exceeds them at several sites), so they count grid electricity. CHP share, within
the return = CHP output / (consumed electricity + CHP output - exported electricity; missing
export = 0), for sites with CHP output > 0. Check: the same share with metered import in place of
the consumed electricity (``chp_share_meter``), at sites that pass the screen in that return,
where the two boundaries agree; at sites outside the band the metered site may be part of the
returned one, so the meter-based share is not used there.

Checks on the 39 sites (lead 1 unless stated; equal-site means, 14-day blocks, 3,999 draws):
* v2 paper (WIS): Chronos-3 Large (history only) minus the refitted and the static long-history
  LightGBM; H1 (flag minus history only on the 22 confirmation holidays, period bootstrap).
* focused draft (CRPS, 13 levels, score.crps13): the eleven comparisons of its Supplementary
  Table "weights", as reference minus alternative (positive favours the alternative), on the 48
  sites of the 2023/24 screen (must reproduce the table's ERIC column) and on the 39 sites.

Writes results/experiments/hospital_forecast_v2/sensitivity/
  eric_years.csv (per site j and return; no site code), eric_years_summary.csv, eric39.csv.
"""

import numpy as np
import pandas as pd
from common import DATA, OUT, load_panel
from event_scores import case_losses, estimate, events, forecasts
from score import Panel, crps13, test_cases

DEST = OUT / "sensitivity"
RETURNS = {
    "2023/24": ("2023-04-01", "2024-03-31"),
    "2024/25": ("2024-04-01", "2025-03-31"),
    "2025/26": ("2025-04-01", "2026-03-31"),
}
# Eleven comparisons of the focused draft's weights table: (label, lead, reference, alternative).
H, C, T, W = ("large_c32768_" + s for s in ("none", "flag", "tempclim", "temp"))
TABLE = [
    ("refit LightGBM -> Large, 1 day", 1, "lgb_long_refit", H),
    ("refit LightGBM -> Large, 14 days", 14, "lgb_long_refit", H),
    ("Large: meter -> calendar", 1, H, C),
    ("Large: calendar -> daily temperature", 1, C, W),
    ("Large: typical -> daily temperature", 1, T, W),
    ("LightGBM once: calendar -> daily temperature", 1, "lgb_long", "lgb_long_temp"),
    ("LightGBM once: typical -> daily temperature", 1, "lgb_long_tempclim", "lgb_long_temp"),
    ("LightGBM refit: calendar -> daily temperature", 1, "lgb_long_refit", "lgb_long_temp_refit"),
    (
        "LightGBM refit: typical -> daily temperature",
        1,
        "lgb_long_tempclim_refit",
        "lgb_long_temp_refit",
    ),
    ("daily temperature: LightGBM once -> Large", 1, "lgb_long_temp", W),
    ("daily temperature: refit LightGBM -> Large", 1, "lgb_long_temp_refit", W),
]
# The table's ERIC column (48 sites) as printed in focused/weights.tex, for the reproduction check.
TABLE_ERIC48 = [0.976, 0.832, 0.091, 0.503, 0.454, 0.085, 0.140, 0.121, 0.156, 1.619, 1.449]


def screen(a, roster, year):
    s, e = RETURNS[year]
    eric = (
        pd.read_parquet(DATA / f"interim/eric_{year.replace('/', '_')}_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    day = pd.to_datetime(a["day"])
    fy = np.asarray((day >= s) & (day <= e))
    y = a["y"][fy]
    r = roster.sort_values("j").reset_index(drop=True)
    x = eric.reindex(r.site)
    cov = np.isfinite(y).mean(0)
    kwh = np.nanmean(y, 0) * fy.sum()
    elec = x.elec_kwh.to_numpy(dtype=float)
    chp_units = x.chp_units.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(elec > 0, kwh / elec, np.nan)
    outside = (ratio < 0.65) | (ratio > 1.5)
    flag = np.select(
        [
            ~(elec > 0),
            cov < 0.8,
            outside & (np.nan_to_num(chp_units) > 0),
            ratio < 0.65,
            ratio > 1.5,
        ],
        ["no_eric", "meter_gaps", "chp_mismatch", "partial_supply", "aggregate_supply"],
        default="ok",
    )
    out = pd.DataFrame(
        {
            "j": r.j,
            "year": year,
            "coverage_fy": cov,
            "meter_kwh": kwh,
            "eric_elec_kwh": elec,
            "energy_ratio": ratio,
            "flag": flag,
            "chp_units": chp_units,
            "acute": r.acute.to_numpy(),
        }
    )
    if "chp_elec_output_kwh" in x:
        gen = x.chp_elec_output_kwh.to_numpy(dtype=float)
        exp = (
            np.nan_to_num(x.exported_elec_kwh.to_numpy(dtype=float))
            if "exported_elec_kwh" in x
            else np.zeros(len(r))
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where((gen > 0) & (elec > 0), gen / (elec + gen - exp), np.nan)
            meter = np.where((gen > 0) & (flag == "ok"), gen / (kwh + gen - exp), np.nan)
        out = out.assign(
            chp_elec_output_kwh=gen, exported_elec_kwh=exp, chp_share=share, chp_share_meter=meter
        )
    return out


def paired_change(p, la, lb):
    r = p.paired(la, lb)
    return dict(
        change=r["change"],
        lo=r["lo"],
        hi=r["hi"],
        sites_better=r["sites_better"],
        sites=r["sites"],
        blocks=r["blocks"],
        draws=r["draws"],
    )


def main():
    DEST.mkdir(exist_ok=True)
    a, roster = load_panel()
    years = pd.concat([screen(a, roster, y) for y in RETURNS], ignore_index=True)
    old = pd.read_csv(DEST / "eric_screen.csv").sort_values("j")
    assert np.array_equal(years.query("year == '2023/24'").flag.to_numpy(), old.flag.to_numpy())
    years.drop(
        columns=["meter_kwh", "eric_elec_kwh", "chp_elec_output_kwh", "exported_elec_kwh"]
    ).to_csv(DEST / "eric_years.csv", index=False)

    ok = years.pivot(index="j", columns="year", values="flag").eq("ok")
    eric48 = set(ok.index[ok["2023/24"]])
    eric39 = set(ok.index[ok.all(axis=1)])
    summary = []
    for y, g in years.groupby("year"):
        row = dict(
            year=y,
            eric_elec=int((g.eric_elec_kwh > 0).sum()),
            passed=int(g.flag.eq("ok").sum()),
            median_ratio_passed=float(g.energy_ratio[g.flag.eq("ok")].median()),
            chp_units_sites=int((g.chp_units > 0).sum()),
        )
        if "chp_share" in g and g.chp_share.notna().any():
            s = g.chp_share.dropna()
            row.update(
                chp_output_sites=int(s.size),
                chp_output_acute=int(g.acute[g.chp_share.notna()].sum()),
                chp_share_median=float(s.median()),
                chp_share_min=float(s.min()),
                chp_share_max=float(s.max()),
                chp_share_above_half=int((s > 0.5).sum()),
                chp_units_no_output=int(((g.chp_units > 0) & g.chp_share.isna()).sum()),
                chp_meter_check_sites=int(g.chp_share_meter.notna().sum()),
                chp_meter_check_maxdiff=float((g.chp_share_meter - g.chp_share).abs().max()),
            )
        summary.append(row)
    summary.append(
        dict(year="all three", passed=len(eric39), lost_from_2023_24=len(eric48 - eric39))
    )
    summary = pd.DataFrame(summary)
    summary.to_csv(DEST / "eric_years_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    rows = []
    # v2 paper, WIS: benchmark at lead 1 and H1 on the 39 sites (and 48 for reference).
    tc = test_cases(1)
    f1 = OUT / "forecasts/d01"
    for name, js in (("eric48", eric48), ("eric39", eric39)):
        sel = tc.j.isin(js).to_numpy()
        p = Panel(tc[sel].reset_index(drop=True), a, roster)
        L = {m: p.losses(np.load(f1 / f"{m}.npy")[sel]) for m in (H, "lgb_long_refit", "lgb_long")}
        for b in ("lgb_long_refit", "lgb_long"):
            for metric in ("wis", "crps"):
                rows.append(
                    dict(
                        paper="v2",
                        estimand="benchmark",
                        subset=name,
                        metric=metric,
                        a=H,
                        b=b,
                        **paired_change(p, L[H][metric], L[b][metric]),
                    )
                )
    ev = events()
    confirm = ev.group.eq("holiday") & ev.split.eq("confirm")
    la = case_losses(forecasts(H), ev, a, roster).wis
    lb = case_losses(forecasts(C), ev, a, roster).wis
    for name, js in (("all", set(roster.j)), ("eric48", eric48), ("eric39", eric39)):
        r = estimate((lb - la).where(confirm & ev.j.isin(js)).to_numpy(), ev)
        rows.append(
            dict(
                paper="v2",
                estimand="H1",
                subset=name,
                metric="wis",
                a=C,
                b=H,
                change=r["estimate"],
                lo=r["lo"],
                hi=r["hi"],
                sites=len(js),
                dates=r["dates"],
                cases=r["cases"],
            )
        )

    # focused draft, CRPS: the eleven table comparisons, reference minus alternative.
    cache = {}
    for name, js in (("eric48", eric48), ("eric39", eric39)):
        for _k, (label, lead, ref, alt) in enumerate(TABLE):
            if (lead, name) not in cache:
                cases = test_cases(lead)
                sel = cases.j.isin(js).to_numpy()
                cache[(lead, name)] = (Panel(cases[sel].reset_index(drop=True), a, roster), sel)
            p, sel = cache[(lead, name)]
            f = OUT / f"forecasts/d{lead:02d}"
            la_, lr_ = (
                crps13(p.y, np.load(f / f"{m}.npy", mmap_mode="r")[sel][p.mask].astype("float64"))
                for m in (alt, ref)
            )
            r = paired_change(p, la_, lr_)  # alternative minus reference
            rows.append(
                dict(
                    paper="focused",
                    estimand=label,
                    subset=name,
                    metric="crps",
                    a=ref,
                    b=alt,
                    lead=lead,
                    change=-r["change"],
                    lo=-r["hi"],
                    hi=-r["lo"],
                    sites_better=r["sites_better"],
                    sites=r["sites"],
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(DEST / "eric39.csv", index=False)
    focused48 = t.query("paper == 'focused' and subset == 'eric48'").change.round(3).to_list()
    np.testing.assert_allclose(focused48, TABLE_ERIC48, atol=0.0006)
    print("focused table ERIC column (48 sites) reproduced")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.drop(columns=["blocks", "draws"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
