"""Score the archived forecasts for Fig. 4 and check them against every published number.

    nice -n 19 .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure4/fig4_scores.py

Writes ``cache/sums_dNN.parquet`` (private to this folder) and ``checks.json`` (anonymous).
Checks, each an assertion:
1. Equal-site mean CRPS of every model and lead against the v2 score table
   (``hospital_forecast_v2/scores/scores.csv``, where filled), the v2 figure summary
   (``advance_information_ncomms/figures/fig2_scores/summary.csv``, all leads) and the article's
   Table 1 (``profiles/revision/main.tex``, rounded to two decimals).
2. Block sums identical to the draft's own cache (``focused/figure_code/cache``, read only).
3. LightGBM refitted every 28 days minus Chronos-3 Large at every lead against the published
   paired table (``clinical_forecasting/analysis/pairs.csv`` and ``clinical_review/revision/
   half_hour_pairs.csv``; stored with the opposite sign), interval and site counts included.
4. Pooled central 80 % coverage and width (kWh) at one day against the v2 score table.
5. Shares at or below each quantile against the v2 reliability data where the model is there.
6. Meter history actually supplied to Chronos at each context cap (672, 8,192, 32,768
   half-hours) at one and seven days: length and share of gap-filled half-hours.
"""

import json
import re

import _fig4 as F4
import numpy as np
import pandas as pd

V2_SUMMARY = F4.ROOT / "results/papers/advance_information_ncomms/figures/fig2_scores/summary.csv"
RELIABILITY = (
    F4.ROOT / "results/papers/advance_information_ncomms/figures/fig2e_reliability_data.csv"
)
FOCUSED_CACHE = F4.STYLE / "cache"
PAIRS = F4.ROOT / "results/papers/clinical_forecasting/analysis/pairs.csv"
PAIRS_REVISION = F4.ROOT / "results/experiments/clinical_review/revision/half_hour_pairs.csv"
TABLE1 = {  # article Table 1 row -> key
    "Latest reading": "last_reading",
    "Same weekday and time": "weekly_persistence",
    "Weighted mean over eight weeks": "weekly_analogue",
    "Kernel density with holidays as Sundays": "kde_holiday",
    "LightGBM, 52 weeks and calendar, fitted once": "lgb_long",
    "LightGBM, refitted every 28 days": "lgb_long_refit",
    "Chronos-3 Large, meter readings alone": F4.REFERENCE,
}


def table1() -> dict:
    rows = {}
    tex = (F4.REVISION / "main.tex").read_text()
    body = tex[tex.index("\\label{tab:benchmark}") :]
    body = body[: body.index("\\end{tabular*}")]
    for line in body.splitlines():
        parts = [p.strip() for p in line.rstrip("\\ ").split("&")]
        if len(parts) == 7 and parts[0] in TABLE1:
            rows[TABLE1[parts[0]]] = [float(x) for x in parts[1:]]
    assert len(rows) == len(TABLE1), rows.keys()
    return rows


def check_means(out: dict) -> None:
    v2 = pd.read_csv(F4.V2 / "scores/scores.csv")
    summary = pd.read_csv(V2_SUMMARY)
    t1 = table1()
    means = {}
    for lead in F4.LEADS:
        for key in F4.KEYS:
            m = F4.mean_ci(lead, key)
            means[f"{key}@{lead}"] = m
            row = v2[v2.lead.eq(lead) & v2.model.eq(key)]
            if len(row) and np.isfinite(row.crps.item()):
                assert abs(m["mean"] - row.crps.item()) < 1e-6, (
                    lead,
                    key,
                    m["mean"],
                    row.crps.item(),
                )
            row = summary[summary.lead.eq(lead) & summary.model.eq(key)]
            assert len(row) == 1 and abs(m["mean"] - row.crps.item()) < 1e-6, (lead, key)
            if key in t1:
                assert round(m["mean"], 2) == t1[key][F4.LEADS.index(lead)], (lead, key, m["mean"])
    out["means"] = {
        k: {x: v[x] for x in ("mean", "lo", "hi", "draws", "blocks", "sites")}
        for k, v in means.items()
    }


def check_focused_cache() -> int:
    compared = 0
    for lead in F4.LEADS:
        theirs = pd.read_parquet(FOCUSED_CACHE / f"fig2_block_sums_d{lead:02d}.parquet")
        ours = F4.sums(lead).query("statistic == 'crps'")
        for key, part in theirs.groupby("model"):
            mine = ours[ours.model.eq(key)].set_index(["block", "j"])
            t = part.set_index(["block", "j"])
            assert mine.index.equals(t.index) or mine.sort_index().index.equals(
                t.sort_index().index
            )
            t = t.reindex(mine.index)
            assert np.array_equal(mine.n.to_numpy(), t.n.to_numpy()), (lead, key)
            assert np.allclose(mine["sum"], t["sum"], rtol=1e-12, atol=1e-12), (lead, key)
            compared += 1
    return compared


def check_pairs(out: dict) -> None:
    published = pd.read_csv(PAIRS)
    revision = pd.read_csv(PAIRS_REVISION)
    rows = {}
    for lead in F4.LEADS:
        s, site = F4.paired(lead, F4.C_MODEL, F4.REFERENCE)
        for table, ref_col in ((published, "rival"), (revision, "reference")):
            r = table[
                table.lead.eq(lead) & table.model.eq(F4.REFERENCE) & table[ref_col].eq(F4.C_MODEL)
            ]
            if lead == 1 or len(r):
                assert len(r) >= 1, (lead, ref_col)
                r = r.iloc[0]
                assert (
                    abs(s["mean"] + r.change) < 1e-6
                    and abs(s["lo"] + r.hi) < 1e-6
                    and abs(s["hi"] + r.lo) < 1e-6
                )
                assert (
                    s["sites_b_better"] == r.sites_better
                    and s["draws"] == r.draws
                    and s["blocks"] == r.blocks
                )
        rows[lead] = s
    assert rows[1]["sites_b_better"] == 77  # brief: lower CRPS at all 77 sites
    out["refit_minus_large"] = rows


def check_coverage(out: dict) -> None:
    v2 = pd.read_csv(F4.V2 / "scores/scores.csv").query("lead == 1").set_index("model")
    cov = {}
    for key in F4.A_MODELS:
        pooled = F4.pooled_share(1, key, "inside80")
        width = F4.pooled_share(1, key, "width80_kwh") / 100
        assert abs(pooled - v2.loc[key, "cover80"]) < 1e-6, (key, pooled)
        assert abs(width - v2.loc[key, "width80_kwh"]) < 1e-6, (key, width)
        site = F4.mean_ci(1, key, "inside80")
        width_scaled = F4.mean_ci(1, key, "width80_scaled")
        cov[key] = dict(
            name=F4.NAME[key], coverage_pooled_pct=pooled, coverage_equal_site_pct=site["mean"],
            coverage_equal_site_lo=site["lo"], coverage_equal_site_hi=site["hi"], width_pooled_kwh=width,
            width_equal_site_pct_of_mean=width_scaled["mean"],
        )  # fmt: skip
    out["coverage80_d01"] = cov


def check_reliability(out: dict) -> None:
    common, _ = F4._v2()
    frozen = pd.read_csv(RELIABILITY)
    compared = 0
    for key in F4.A_MODELS:
        for level in common.LEVELS:
            share = F4.pooled_share(1, key, "below", level)
            r = frozen[frozen.model.eq(key) & np.isclose(frozen.level, level)]
            if len(r):
                assert abs(share - r.share_pct.item()) < 5.1e-5, (
                    key,
                    level,
                    share,
                    r.share_pct.item(),
                )  # stored to 4 dp
                compared += 1
    out["reliability_points_matched"] = compared


def history(out: dict) -> pd.DataFrame:
    """Length and gap-filled share of the history Chronos received (foundation.inputs_for rule)."""
    common, score = F4._v2()
    a, _ = common.load_panel()
    start_of = np.argmax(np.isfinite(a["y"]), axis=0)
    original = np.isfinite(a["y"])
    rows = []
    for lead in (1, 7):
        cases = score.test_cases(lead)
        last, j = cases["last"].to_numpy(), cases.j.to_numpy()
        cum = np.vstack([np.zeros((1, original.shape[1]), int), np.cumsum(original, axis=0)])
        for cap in (672, 8192, 32768):
            begin = np.maximum(last - cap + 1, start_of[j])
            length = last - begin + 1
            n_orig = cum[last + 1, j] - cum[begin, j]
            filled = 100 * (1 - n_orig / length)
            site_min = pd.Series(length).groupby(j).min()
            rows.append(
                dict(
                    lead=lead,
                    cap_half_hours=cap,
                    cap_weeks=round(cap / 336, 1),
                    cases=len(cases),
                    sites=len(np.unique(j)),
                    cases_at_cap_pct=100 * float(np.mean(length == cap)),
                    sites_always_at_cap=int((site_min == cap).sum()),
                    median_half_hours=float(np.median(length)),
                    min_half_hours=int(length.min()),
                    min_weeks=round(int(length.min()) / 336, 1),
                    filled_mean_pct=float(filled.mean()),
                    filled_p95_pct=float(np.quantile(filled, 0.95)),
                    filled_max_pct=float(filled.max()),
                )  # fmt: skip
            )
    d = pd.DataFrame(rows)
    out["history"] = d.to_dict(orient="records")
    return d


def main():
    out = {}
    for lead in F4.LEADS:
        F4.sums(lead)
    check_means(out)
    out["focused_cache_models_matched"] = check_focused_cache()
    check_pairs(out)
    check_coverage(out)
    check_reliability(out)
    h = history(out)
    print(h.round(2).to_string())
    for k in (
        "last_reading@1",
        "weekly_persistence@1",
        "weekly_analogue@1",
        "lgb_long_refit@1",
        f"{F4.REFERENCE}@1",
    ):
        print(k, round(out["means"][k]["mean"], 2))
    print(
        "refit - large d01",
        {k: out["refit_minus_large"][1][k] for k in ("mean", "lo", "hi", "sites_b_better")},
    )
    print(json.dumps(out["coverage80_d01"], indent=1))
    text = json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    assert not re.search(r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{5}\b", text), (
        "site-like code in checks"
    )
    (F4.HERE / "checks.json").write_text(text)


if __name__ == "__main__":
    main()
