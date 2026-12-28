"""More days with extreme demand, or larger increases on these days? And where does the uncertainty come from?

often   For each site and model, a high-demand day is a 24-hour window whose median forecast exceeds the level that the forecasts with the issued
        weather exceed on 5% of windows of the season. Under other weather: share of windows above this level (frequency) and mean excess on
        them (size, % of mean demand). 2040s: interpolated between the runs, SSP2-4.5.
spread  Range of the change on the hottest (coldest) 5% of days when one source varies: emission scenario, response of the climate, weather of the
        season, forecasting model, hospital.

    python often_and_size.py          writes often_and_size.csv and uncertainty_sources.csv
"""

import numpy as np
import pandas as pd
from decades import steps
from response import frame
from rich_results import MODELS, get, interval, weights
from scenario_base import HOME, PRIVATE, four, panel


def often(a):
    f, w, grp = frame(a), weights(), four(a)
    s = steps().query("scenario == 'SSP2-4.5' and decade == '2040s'").set_index("since").best
    cases = {
        "summer": ((6, 7, 8), {"2022": ("s2022", None, 0), "2026": ("s2026", None, 0), "2040s": ("", "g2", s["present"]), "2026 in the 2040s": ("s2026", "s2026g2", s["s2026"])}),
        "winter": ((12, 1, 2), {"2010 to 2011": ("w2010", None, 0), "2040s": ("", "g2", s["present"]), "2010 to 2011 in the 2040s": ("w2010", "w2010g2", s["w2010"])}),
    }  # fmt: skip
    kw, rows = np.asarray(a["scale"], float), []
    groups = {
        "All sites": (grp >= 0, 1),
        "All sites, demand-weighted": (grp >= 0, kw),
        "Without acute CHP": (grp != 1, 1),
        "Acute": (grp < 2, 1),
        "Other inpatient": (grp == 2, 1),
        "Other clinical": (grp == 3, 1),
    }
    for m in MODELS:
        b = get(a, m, "issued")["mean"]
        for season, (months, plan) in cases.items():
            inside = np.isin(f["month"], months)
            level = np.nanquantile(
                np.where(inside, b, np.nan).transpose(1, 0, 2).reshape(77, -1), 0.95, axis=1
            )[None, :, None]
            for case, (event, warm, step) in {"now": ("", None, 0), **plan}.items():
                v = b if not event else (get(a, m, event) or {}).get("mean")
                if v is None:
                    continue
                if warm:
                    g = get(a, m, warm)
                    if g is None:
                        continue
                    v = (
                        v + (g["mean"] - v) * min(step / 0.5, 1)
                        if step <= 0.5
                        else v + (g["mean"] - v) * step / 0.5
                    )
                ok = inside & np.isfinite(v)
                if case == "now":  # the same issues as the extreme season
                    ok &= np.isfinite(
                        get(a, m, {"summer": "s2026", "winter": "w2010"}[season])["mean"]
                    )
                up0 = (b > level).astype(float)
                up = (v > level).astype(float)
                more = np.where(v > level, v - level, 0)
                for name, (k, u) in groups.items():
                    keep = ok & k[None, :, None]
                    c = np.broadcast_to(
                        np.broadcast_to(u, 77)[None, :, None] / np.mean(np.broadcast_to(u, 77)[k]),
                        v.shape,
                    )
                    freq = interval(np.where(keep, up * c, 0), keep, f["block"], w)
                    hit = keep & (up > 0)
                    size = (
                        interval(np.where(hit, v - level, 0), hit, f["block"], w)
                        if hit.any()
                        else (np.nan,) * 3
                    )
                    hit0 = keep & (up0 > 0)  # the same windows with the issued weather
                    now = (
                        100 * np.where(keep, up0 * c, 0)[keep].mean(),
                        (b - level)[hit0].mean() if hit0.any() else np.nan,
                    )
                    rows.append(
                        (
                            m,
                            season,
                            case,
                            name,
                            *now,
                            100 * freq[0],
                            100 * freq[1],
                            100 * freq[2],
                            *size,
                            *interval(np.where(keep, more * c, 0), keep, f["block"], w),
                            int(keep.any((1, 2)).sum()),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "season",
            "weather",
            "group",
            "often_now",
            "size_now",
            "often",
            "often_lo",
            "often_hi",
            "size",
            "size_lo",
            "size_hi",
            "total",
            "total_lo",
            "total_hi",
            "issues",
        ],
    )
    t.to_csv(HOME / "often_and_size.csv", index=False)
    return t


def spread(a):
    t, d = pd.read_csv(HOME / "rich_changes.csv"), pd.read_csv(HOME / "decade_demand.csv")
    c = pd.read_csv(HOME / "climate_extremes.csv")
    now = (
        steps()
        .query("scenario == 'SSP2-4.5' and decade == '2040s' and since == 'present'")
        .best.iloc[0]
    )
    rows = []
    with np.load(PRIVATE / "rich_sites.npz") as z:
        sites = {k: z[k] for k in z.files}
    for side, season, event, extreme in (
        ("heat", "summer", "s2026", "hottest 5%, summer"),
        ("cold", "winter", "w2010", "coldest 5%, winter"),
    ):
        for model in ("large", "regression"):
            q = t[
                t.model.eq(model)
                & t.season.eq(season)
                & t.days.eq("extreme")
                & t.outcome.eq("mean")
                & t.group.eq("All sites")
                & t.lead.eq(0)
                & t.issues.eq("own")
            ].set_index("scenario")
            p = d[
                d.model.eq(model)
                & d.season.eq(season)
                & d.days.eq("extreme")
                & d.outcome.eq("mean")
                & d.group.eq("All sites")
                & d.weather.eq("present")
                & d.decade.eq("2040s")
            ].set_index("scenario")
            rows.append(
                (
                    side,
                    model,
                    "emission scenario, 2040s",
                    p.change["SSP2-4.5"],
                    p.change.min(),
                    p.change.max(),
                    "three scenarios",
                )
            )
            rows.append(
                (
                    side,
                    model,
                    "global warming, 2040s",
                    p.change["SSP2-4.5"],
                    *sorted((p.low_warming["SSP2-4.5"], p.high_warming["SSP2-4.5"])),
                    "5 to 95% of the IPCC assessment",
                )
            )
            per = q.change["g2"] / q.warming["g2"]  # % of mean demand per deg C on these days
            got = []
            for _, g in c[c.extreme.eq(extreme)].groupby("model"):
                g = g.sort_values("level")
                if len(g) > 1:
                    got.append(per * np.interp(now, g.level - 1.5, g.strength - g.strength.iloc[0]))
            rows.append(
                (
                    side,
                    model,
                    "climate model, 2040s",
                    np.median(got),
                    min(got),
                    max(got),
                    f"{len(got)} models",
                )
            )
            v = [
                q.change[k]
                for k in (("s2022", "s2026") if side == "heat" else ("w2010", "c2018"))
                if k in q.index
            ]
            if side == "cold":
                x = t[
                    t.model.eq(model)
                    & t.scenario.eq("c2018")
                    & t.days.eq("extreme")
                    & t.outcome.eq("mean")
                    & t.group.eq("All sites")
                    & t.lead.eq(0)
                    & t.issues.eq("own")
                ]
                v = [q.change["w2010"], x.change.iloc[0]]
            rows.append(
                (side, model, "extreme season", q.change[event], min(v), max(v), "two past seasons")
            )
            s = sites[f"{model}|{event}|{season}|extreme"]
            rows.append(
                (
                    side,
                    model,
                    "hospital",
                    np.nanmedian(s),
                    *np.nanpercentile(s, [10, 90]),
                    "10 to 90% of the sites",
                )
            )
        q = (
            t[
                t.scenario.eq(event)
                & t.season.eq(season)
                & t.days.eq("extreme")
                & t.outcome.eq("mean")
                & t.group.eq("All sites")
                & t.lead.eq(0)
                & t.issues.eq("own")
            ]
            .set_index("model")
            .change
        )
        rows.append((side, "all", "forecasting model", q["large"], q.min(), q.max(), "six models"))
    o = pd.DataFrame(rows, columns=["side", "model", "source", "centre", "low", "high", "what"])
    o["range"] = o.high - o.low
    o.to_csv(HOME / "uncertainty_sources.csv", index=False)
    return o


if __name__ == "__main__":
    a = panel()
    pd.set_option("display.width", 220, "display.max_rows", 300)
    o = spread(a)
    print(o.round(2).to_string(index=False))
    t = often(a)
    k = t[
        t.group.isin(["All sites", "Acute", "Other clinical", "All sites, demand-weighted"])
    ].assign(
        v=lambda d: [
            f"{y:.1f}>{x:.1f} [{lo:.1f},{h:.1f}] / {z:.1f}>{s:.1f}"
            for y, x, lo, h, z, s in zip(
                d.often_now, d.often, d.often_lo, d.often_hi, d.size_now, d["size"], strict=False
            )
        ]
    )
    print(
        k[k.model.isin(["large", "base", "regression", "lightgbm"])]
        .pivot(index=["season", "weather", "group"], columns="model", values="v")
        .to_string()
    )
