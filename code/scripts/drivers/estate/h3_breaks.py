"""H3: level shifts in weather- and calendar-adjusted daily import, and their known causes.

Hypothesis (stated before the test): structural breaks in a site's daily import line up with
known estate events (a PSDS project at the trust, an ERIC change, a REPD solar date, a Great
British Energy solar grant, a CHP change) more often than breaks at random dates would.

Method
1. For each site, OLS of log daily mean kW on the cold dose (degrees below 14 C), the heat dose
   (above 20 C), solar radiation, weekday, bank holidays, the Christmas period and the school
   summer holiday, plus one intercept for each segment of the previous pass (two passes, so a
   level shift does not leak into the weather slopes). Residuals are winsorised at five robust
   standard deviations (outage and strike days).
2. PELT (``ruptures``, L2 cost, segments of at least 28 days) on the residual series with the
   penalty ``beta * lrv * log(n)``, where ``lrv`` is the residual's long-run variance under an
   AR(1) fitted after a 91-day running median is taken out. ``beta`` is calibrated, not chosen:
   on simulated AR(1) series without a break (the sites' 75th-percentile autocorrelation and
   the median length), it is the smallest value on a grid at which no more than 5% of series
   show any break. The detection power for 5% and 10% steps is reported with it.
3. Each break is matched to dated causes: PSDS project windows at the trust (works start minus
   3 months to completion plus 6 months; site-named projects separately), ERIC changes in the
   financial year of the break plus or minus 3 months (heat pumps up, LED coverage up 10 points
   or more, solar new or grown by half, CHP units or capacity changed, floor area changed by
   more than 5%), REPD solar operational dates within 3 months, Great British Energy solar
   grants (installed 2025/26). Breaks at CHP sites are counted apart (plant state).
4. Second confirmation (placebo): the same matching for break dates drawn at random within each
   site's admissible days, 3,999 draws; the chance share and its 95% range.

The calibration (about six minutes) is stored in ``penalty_calibration.csv`` and reused;
``--recalibrate`` repeats it. Breaks are labelled 'excursion' (new level under 91 days, then
at least half taken back), 'return' (the break that ends an excursion) or 'shift'
(persistent); the match is repeated for persistent shifts, for shifts whose sign agrees with
the cause (heat pumps up; LED and solar down), and with the penalty doubled.

Outputs (``results/experiments/drivers/estate/``): ``breaks.csv``, ``break_sites.csv``,
``penalty_calibration.csv``, ``h3_summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

MIN_SEG = 28
SHORT = 91
MIN_DAYS = 365
BETAS = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0)
N_SIM = 400
FWER = 0.05
MARGIN = pd.Timedelta(days=92)
PSDS_AFTER = pd.Timedelta(days=183)
FY = {
    "fy2425": (pd.Timestamp("2024-04-01"), pd.Timestamp("2025-04-01")),
    "fy2526": (pd.Timestamp("2025-04-01"), pd.Timestamp("2026-04-01")),
}
GBE = (pd.Timestamp("2025-04-01"), pd.Timestamp("2026-05-09"))


def design(d: pd.DataFrame, segments: np.ndarray | None = None) -> np.ndarray:
    dow = pd.get_dummies(d["date"].dt.dayofweek).reindex(columns=range(7), fill_value=0)
    cols = [
        d["hdd14"].to_numpy(),
        d["cdd20"].to_numpy(),
        d["solar_kwh_m2"].to_numpy(),
        d["holiday"].to_numpy(),
        d["christmas"].to_numpy(),
        d["school_summer"].to_numpy(),
        *dow.to_numpy(float)[:, 1:].T,
    ]
    x = np.column_stack(cols).astype(float)
    seg = np.ones((len(d), 1)) if segments is None else pd.get_dummies(segments).to_numpy(float)
    x = x[:, x.std(axis=0) > 0]
    return np.column_stack([seg, x])


def residuals(d: pd.DataFrame, segments: np.ndarray | None = None) -> np.ndarray:
    x = design(d, segments)
    y = d["log_kw"].to_numpy()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    if segments is None:
        return y - x @ beta
    # keep the segment levels in the residual: remove only weather and calendar
    k = len(np.unique(segments))
    return y - x[:, k:] @ beta[k:]


def winsor(r: np.ndarray, k: float = 5.0) -> np.ndarray:
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    return np.clip(r, med - k * mad, med + k * mad)


def ar1(r: np.ndarray) -> tuple[float, float]:
    """Lag-1 autocorrelation and marginal variance after a 91-day running median."""
    s = pd.Series(r)
    d = (s - s.rolling(91, center=True, min_periods=30).median()).to_numpy()
    d = d[np.isfinite(d)]
    rho = float(np.corrcoef(d[:-1], d[1:])[0, 1])
    return min(max(rho, 0.0), 0.95), float(np.var(d))


def lrv(rho: float, var: float) -> float:
    return var * (1 + rho) / (1 - rho)


def pelt(x: np.ndarray, pen: float, m: int = MIN_SEG) -> list[int]:
    """Exact PELT for changes in mean (L2 cost, segments of at least ``m``); the same optimum
    as ``ruptures.Pelt(model="l2", jump=1)``, written with cumulative sums for speed. Returns
    the first index of each new segment."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    s1 = np.r_[0.0, np.cumsum(x)]
    s2 = np.r_[0.0, np.cumsum(x * x)]
    f = np.full(n + 1, np.inf)
    f[0] = -pen
    last = np.zeros(n + 1, dtype=int)
    r = np.array([0])
    for t in range(m, n + 1):
        ready = t - r >= m
        cand = r[ready]
        seg = s2[t] - s2[cand] - (s1[t] - s1[cand]) ** 2 / (t - cand)
        vals = f[cand] + seg + pen
        i = int(np.argmin(vals))
        f[t], last[t] = vals[i], cand[i]
        r = np.r_[cand[f[cand] + seg <= f[t]], r[~ready], t]
    out, t = [], n
    while t > 0:
        t = last[t]
        if t > 0:
            out.append(int(t))
    return sorted(out)


def simulate(rho: float, n: int, rng, step: float = 0.0) -> np.ndarray:
    e = rng.standard_normal(n + 200)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * e[t]
    x = x[200:]
    if step:
        x[n // 2 :] += step
    return x


def calibrate(rhos: np.ndarray, n: int, sigma: float) -> tuple[float, pd.DataFrame]:
    rng = np.random.default_rng(c.SEED)
    rows = []
    q = {"p50": np.quantile(rhos, 0.5), "p75": np.quantile(rhos, 0.75)}
    for tag, rho in q.items():
        sims = [simulate(rho, n, rng) for _ in range(N_SIM)]
        lr = lrv(rho, 1.0)
        for b in BETAS:
            pen = b * lr * np.log(n)
            fw = np.mean([len(pelt(s, pen)) > 0 for s in sims])
            rows.append({"rho_quantile": tag, "rho": rho, "beta": b, "false_break_share": fw})
    cal = pd.DataFrame(rows)
    ok = cal[(cal["rho_quantile"] == "p75") & (cal["false_break_share"] <= FWER)]
    beta = float(ok["beta"].min())
    # power at the chosen beta, median autocorrelation, steps of 5% and 10% in sigma units
    rho = q["p50"]
    pen = beta * lrv(rho, 1.0) * np.log(n)
    for pct in (5.0, 10.0):
        step = np.log1p(pct / 100) / sigma
        hits = np.mean([len(pelt(simulate(rho, n, rng, step), pen)) > 0 for _ in range(N_SIM)])
        rows.append(
            {"rho_quantile": "p50", "rho": rho, "beta": beta, "power_step_pct": pct, "power": hits}
        )
    return beta, pd.DataFrame(rows)


def detect(df: pd.DataFrame, beta: float | None, stats: dict | None = None):
    """Breaks for every site; with ``beta`` None, return each site's (rho, var, n) only."""
    rows, site_rows = [], []
    for site, d in df.groupby("site_code"):
        d = d.sort_values("date").dropna(subset=["log_kw", "hdd14", "cdd20", "solar_kwh_m2"])
        if len(d) < MIN_DAYS:
            continue
        r = winsor(residuals(d))
        rho, var = ar1(r)
        if beta is None:
            site_rows.append({"site_code": site, "rho": rho, "var": var, "n": len(d)})
            continue
        pen = beta * lrv(rho, var) * np.log(len(d))
        bk = pelt(r, pen)
        for _ in range(2):  # refit the weather terms with segment intercepts
            seg = np.searchsorted(np.array(bk), np.arange(len(d)), side="right")
            r = winsor(residuals(d, seg if bk else None))
            bk = pelt(r, pen)
        edges = [0, *bk, len(d)]
        dates = d["date"].to_numpy()
        for i in range(1, len(edges) - 1):
            before = r[edges[i - 1] : edges[i]]
            after = r[edges[i] : edges[i + 1]]
            rows.append(
                {
                    "site_code": site,
                    "date": pd.Timestamp(dates[edges[i]]),
                    "change_pct": 100 * np.expm1(after.mean() - before.mean()),
                    "z": (after.mean() - before.mean())
                    / np.sqrt(lrv(rho, var) * (1 / len(before) + 1 / len(after))),
                    "days_before": len(before),
                    "days_after": len(after),
                }
            )
        site_rows.append(
            {
                "site_code": site,
                "rho": rho,
                "var": var,
                "n": len(d),
                "first": d["date"].min(),
                "last": d["date"].max(),
                "breaks": len(edges) - 2,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(site_rows)


def cause_table(sites: pd.Index) -> dict:
    """Dated cause windows for each site: list of (kind, start, end)."""
    meta = c.site_meta(sites)
    proj, links = c.psds(meta)
    ch = c.eric_changes(sites)
    ctx = pd.read_parquet(c.INTERIM / "site_context.parquet").drop_duplicates("site_code")
    ctx = ctx.set_index("site_code").reindex(sites)
    gbe = pd.read_csv(c.EXPERIMENTS / "solar_programme/funded_sites.csv")["site_code"]
    win: dict[str, list] = {s: [] for s in sites}
    named = links.merge(proj, on="project_id")
    for p in proj.itertuples():
        lo, hi = p.works_from - MARGIN, p.complete_by + PSDS_AFTER
        for s in meta.index[meta["trust_code"] == p.trust_code]:
            site_named = ((named["project_id"] == p.project_id) & (named["site_code"] == s)).any()
            win[s].append(("psds_site" if site_named else "psds_trust", lo, hi))
    for tag, (a, b) in FY.items():
        flag = (
            ch[f"hp_up_{tag}"]
            | (ch[f"led_change_{tag}"].fillna(0) >= 10)
            | ch[f"solar_up_{tag}"]
            | ch[f"chp_change_{tag}"]
            | ch[f"gia_change_{tag}"]
        )
        for s in flag.index[flag]:
            kinds = [
                k
                for k, v in (
                    ("eric_heat_pumps", ch.loc[s, f"hp_up_{tag}"]),
                    ("eric_led", (ch.loc[s, f"led_change_{tag}"] or 0) >= 10),
                    ("eric_solar", ch.loc[s, f"solar_up_{tag}"]),
                    ("eric_chp", ch.loc[s, f"chp_change_{tag}"]),
                    ("eric_floor_area", ch.loc[s, f"gia_change_{tag}"]),
                )
                if v
            ]
            for k in kinds:
                win[s].append((k, a - MARGIN, b + MARGIN))
    for s, d in ctx["repd_solar_first_operational"].dropna().items():
        d = pd.Timestamp(d)
        win[s].append(("repd_solar", d - MARGIN, d + MARGIN))
    for s in set(gbe) & set(sites):
        win[s].append(("gbe_solar", *GBE))
    return {"windows": win, "meta": meta, "proj": proj, "links": links, "changes": ch}


def match(dates: pd.Series, sites: pd.Series, win: dict) -> pd.DataFrame:
    rows = []
    for s, d in zip(sites, dates, strict=True):
        kinds = sorted({k for k, lo, hi in win.get(s, []) if lo <= d <= hi})
        rows.append(kinds)
    out = pd.DataFrame({"causes": [";".join(k) for k in rows]})
    out["any_cause"] = [bool(k) for k in rows]
    out["psds"] = [any(x.startswith("psds") for x in k) for k in rows]
    out["eric"] = [any(x.startswith("eric") for x in k) for k in rows]
    out["solar_date"] = [any(x in ("repd_solar", "gbe_solar") for x in k) for k in rows]
    return out


#: Expected sign of the import change for each cause (0: either).
SIGN = {
    "eric_heat_pumps": 1,
    "eric_led": -1,
    "eric_solar": -1,
    "gbe_solar": -1,
    "repd_solar": -1,
    "eric_chp": 0,
    "eric_floor_area": 0,
    "psds_site": 0,
    "psds_trust": 0,
}


def directional(br: pd.DataFrame, win: dict) -> np.ndarray:
    """A break matches when a cause window covers it and the cause's sign agrees (or is open)."""
    out = []
    for s, d, ch in zip(br["site_code"], br["date"], br["change_pct"], strict=True):
        sg = np.sign(ch)
        out.append(any(lo <= d <= hi and SIGN[k] in (0, sg) for k, lo, hi in win.get(s, [])))
    return np.array(out)


def placebo_directional(br: pd.DataFrame, info: pd.DataFrame, win: dict, rng) -> np.ndarray:
    inf = info.set_index("site_code")
    cover = {}
    for s in br["site_code"].unique():
        days = pd.date_range(
            inf.loc[s, "first"] + pd.Timedelta(days=MIN_SEG),
            inf.loc[s, "last"] - pd.Timedelta(days=MIN_SEG),
        )
        for sg in (-1, 1):
            hit = np.zeros(len(days), bool)
            for k, lo, hi in win.get(s, []):
                if SIGN[k] in (0, sg):
                    hit |= (days >= lo) & (days <= hi)
            cover[(s, sg)] = hit
    keys = [(s, int(np.sign(ch))) for s, ch in zip(br["site_code"], br["change_pct"], strict=True)]
    out = np.empty(c.DRAWS)
    for i in range(c.DRAWS):
        out[i] = np.mean([cover[k][rng.integers(0, len(cover[k]))] for k in keys])
    return out


def placebo(br: pd.DataFrame, info: pd.DataFrame, win: dict, rng) -> np.ndarray:
    """Matched share for random break dates within each site's admissible days."""
    per = br.groupby("site_code").size()
    inf = info.set_index("site_code")
    # pre-compute, for every site, a daily indicator of 'some cause window covers this day'
    cover = {}
    for s in per.index:
        days = pd.date_range(
            inf.loc[s, "first"] + pd.Timedelta(days=MIN_SEG),
            inf.loc[s, "last"] - pd.Timedelta(days=MIN_SEG),
        )
        hit = np.zeros(len(days), bool)
        for _, lo, hi in win.get(s, []):
            hit |= (days >= lo) & (days <= hi)
        cover[s] = hit
    out = np.empty(c.DRAWS)
    total = per.sum()
    for i in range(c.DRAWS):
        m = 0
        for s, k in per.items():
            m += cover[s][rng.integers(0, len(cover[s]), k)].sum()
        out[i] = m / total
    return out


def kinds(br: pd.DataFrame) -> list[str]:
    """'excursion' when the new level lasts under 91 days and the next break takes back at
    least half of it, 'return' for that next break, else 'shift' (a persistent level shift)."""
    out = []
    for _, g in br.groupby("site_code", sort=False):
        g = g.sort_values("date")
        ch = np.log1p(g["change_pct"].to_numpy() / 100)
        after = g["days_after"].to_numpy()
        prev = None
        for i in range(len(g)):
            nxt = ch[i + 1] if i + 1 < len(g) else np.nan
            back = (
                np.isfinite(nxt) and np.sign(nxt) != np.sign(ch[i]) and abs(nxt) >= 0.5 * abs(ch[i])
            )
            if prev == "excursion":
                label = "return"
            elif after[i] < SHORT and back:
                label = "excursion"
            else:
                label = "shift"
            out.append((g.index[i], label))
            prev = label
    return pd.Series(dict(out)).reindex(br.index).tolist()


def run() -> dict:
    c.OUT.mkdir(parents=True, exist_ok=True)
    df = c.panel()
    _, first = detect(df, None)
    n_med = int(first["n"].median())
    sigma = float(np.sqrt(first["var"].median()))
    cal_path = c.OUT / "penalty_calibration.csv"
    if cal_path.exists() and "--recalibrate" not in sys.argv:
        cal = pd.read_csv(cal_path)
        beta = float(cal.dropna(subset=["power"])["beta"].iloc[0])
    else:
        beta, cal = calibrate(first["rho"].to_numpy(), n_med, sigma)
        cal.to_csv(cal_path, index=False)
    br, info = detect(df, beta)
    sens, strict = {}, None
    for f in (0.5, 2.0):
        b2, _ = detect(df, beta * f)
        sens[f"beta_x{f}"] = int(len(b2))
        if f == 2.0:
            strict = b2
    sites = pd.Index(info["site_code"])
    ct = cause_table(sites)
    m = match(br["date"], br["site_code"], ct["windows"])
    br = pd.concat([br.reset_index(drop=True), m], axis=1)
    meta = ct["meta"]
    br["chp_site"] = br["site_code"].map(meta["chp"]).fillna(False)
    br["trust_code"] = br["site_code"].map(meta["trust_code"])
    br["abs_change_pct"] = br["change_pct"].abs()
    br["kind"] = kinds(br)
    br["size_bin"] = pd.cut(
        br["abs_change_pct"],
        [0, 5, 10, 20, np.inf],
        right=False,
        labels=["<5", "5-10", "10-20", ">=20"],
    )
    br.to_csv(c.OUT / "breaks.csv", index=False)
    info = info.merge(
        meta[["trust_code", "chp", "inpatient"]], left_on="site_code", right_index=True
    )
    info.to_csv(c.OUT / "break_sites.csv", index=False)
    rng = np.random.default_rng(c.SEED)
    chance = placebo(br, info, ct["windows"], rng)
    obs = float(br["any_cause"].mean())
    # whole-trust bootstrap of the observed matched share and of the excess over chance
    t = br["trust_code"].to_numpy()

    def share(idx):
        return float(br["any_cause"].to_numpy()[idx].mean())

    boot = c.trust_boot(share, pd.Series(t))
    lo, hi = c.interval(boot)
    no_chp = br[~br["chp_site"]]
    summary = {
        "sites": int(len(info)),
        "median_days": n_med,
        "beta": beta,
        "rho_median": float(first["rho"].median()),
        "rho_p75": float(first["rho"].quantile(0.75)),
        "false_break_share_at_beta": float(
            cal[(cal["beta"] == beta) & (cal["rho_quantile"] == "p75")]["false_break_share"].iloc[0]
        ),
        "power": cal.dropna(subset=["power"])[["power_step_pct", "power"]]
        .set_index("power_step_pct")["power"]
        .to_dict(),
        "breaks": int(len(br)),
        "breaks_sensitivity": sens,
        "sites_with_break": int((info["breaks"] > 0).sum()),
        "breaks_up": int((br["change_pct"] > 0).sum()),
        "breaks_down": int((br["change_pct"] < 0).sum()),
        "median_abs_change_pct": float(br["abs_change_pct"].median()),
        "size_bins": br["size_bin"].value_counts().sort_index().astype(int).to_dict(),
        "breaks_at_chp_sites": int(br["chp_site"].sum()),
        "share_breaks_at_chp_sites": float(br["chp_site"].mean()),
        "share_sites_chp": float(info["chp"].mean()),
        "matched_share": obs,
        "matched_share_ci": [lo, hi],
        "matched_counts": {
            k: int(br[k].sum()) for k in ("any_cause", "psds", "eric", "solar_date")
        },
        "matched_by_kind": br["causes"]
        .str.split(";")
        .explode()
        .replace("", np.nan)
        .dropna()
        .value_counts()
        .to_dict(),
        "chance_share": float(chance.mean()),
        "chance_share_ci": list(c.interval(chance)),
        "excess_pts": 100 * (obs - float(chance.mean())),
        "p_placebo": float((np.sum(chance >= obs) + 1) / (len(chance) + 1)),
        "no_chp_breaks": int(len(no_chp)),
        "no_chp_matched_share": float(no_chp["any_cause"].mean()),
        "big_breaks": int((br["abs_change_pct"] >= 10).sum()),
        "big_matched_share": float(br.loc[br["abs_change_pct"] >= 10, "any_cause"].mean()),
    }
    shifts = br[br["kind"] == "shift"]
    cs = placebo(shifts, info, ct["windows"], np.random.default_rng(c.SEED + 2))
    t_s = shifts["trust_code"].to_numpy()
    bs = c.trust_boot(lambda idx: float(shifts["any_cause"].to_numpy()[idx].mean()), pd.Series(t_s))
    summary.update(
        {
            "kinds": br["kind"].value_counts().to_dict(),
            "shift_median_abs_change_pct": float(shifts["abs_change_pct"].median()),
            "shift_sizes": shifts["size_bin"].value_counts().sort_index().astype(int).to_dict(),
            "shifts_matched_share": float(shifts["any_cause"].mean()),
            "shifts_matched_share_ci": list(c.interval(bs)),
            "shifts_chance_share": float(cs.mean()),
            "shifts_chance_share_ci": list(c.interval(cs)),
            "shifts_p_placebo": float(
                (np.sum(cs >= shifts["any_cause"].mean()) + 1) / (len(cs) + 1)
            ),
            "shifts_matched_by_kind": shifts["causes"]
            .str.split(";")
            .explode()
            .replace("", np.nan)
            .dropna()
            .value_counts()
            .to_dict(),
            "shifts_at_chp_sites": int(shifts["chp_site"].sum()),
            "excursions_at_chp_sites_share": float(
                br.loc[br["kind"] == "excursion", "chp_site"].mean()
            ),
            "sites_with_shift": int(shifts["site_code"].nunique()),
            "shifts_per_site_median": float(
                shifts.groupby("site_code").size().reindex(info["site_code"]).fillna(0).median()
            ),
        }
    )
    br["directional"] = directional(br, ct["windows"])
    br.to_csv(c.OUT / "breaks.csv", index=False)
    shifts = br[br["kind"] == "shift"]
    cd = placebo_directional(shifts, info, ct["windows"], np.random.default_rng(c.SEED + 3))
    bd = c.trust_boot(
        lambda idx: float(shifts["directional"].to_numpy()[idx].mean()), shifts["trust_code"]
    )
    summary.update(
        {
            "shifts_directional_share": float(shifts["directional"].mean()),
            "shifts_directional_share_ci": list(c.interval(bd)),
            "shifts_directional_chance": float(cd.mean()),
            "shifts_directional_chance_ci": list(c.interval(cd)),
            "shifts_directional_p": float(
                (np.sum(cd >= shifts["directional"].mean()) + 1) / (len(cd) + 1)
            ),
        }
    )
    # the same test with the penalty doubled (fewer, larger breaks)
    strict["kind"] = kinds(strict)
    strict = pd.concat(
        [strict.reset_index(drop=True), match(strict["date"], strict["site_code"], ct["windows"])],
        axis=1,
    )
    ss = strict[strict["kind"] == "shift"]
    cs2 = placebo(ss, info, ct["windows"], np.random.default_rng(c.SEED + 4))
    summary.update(
        {
            "strict_breaks": int(len(strict)),
            "strict_shifts": int(len(ss)),
            "strict_shift_median_abs_change_pct": float(
                100 * np.abs(ss["change_pct"] / 100).median()
            ),
            "strict_shifts_matched_share": float(ss["any_cause"].mean()),
            "strict_shifts_chance_share": float(cs2.mean()),
            "strict_shifts_chance_ci": list(c.interval(cs2)),
            "strict_shifts_p": float((np.sum(cs2 >= ss["any_cause"].mean()) + 1) / (len(cs2) + 1)),
        }
    )
    big = br["abs_change_pct"] >= 10
    if big.any():
        cb = placebo(br[big], info, ct["windows"], np.random.default_rng(c.SEED + 1))
        summary["big_chance_share"] = float(cb.mean())
        summary["big_chance_share_ci"] = list(c.interval(cb))
    (c.OUT / "h3_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str))
    return summary


if __name__ == "__main__":
    run()
