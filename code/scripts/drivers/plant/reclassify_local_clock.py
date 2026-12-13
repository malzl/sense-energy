"""Re-run the hourly part of the earlier CHP dispatch classification with the meter stamps read
as local clock time.

The earlier work (``sense_energy.analysis.chp_dispatch``, results in
results/experiments/chp_dispatch) built hourly import with ``hourly_response.hour_means``, which
converts the stored stamps from UTC to Europe/London. The stamps are already local clock time,
so in British Summer Time its "16:00-19:00" held the readings of 15:00-18:00 and each meter hour
met the power price of the hour after. This script repeats the same regressions (site x date and
site x hour x month effects; one price and one red-band term for each CHP site and a pooled
placebo term for sites without CHP; Driscoll-Kraay over hours, lag 48) on wall-clock hours, then
the same classification rules, and lists the sites whose flags change. The daily part (heat-led)
is unaffected and is read from the earlier daily.csv.

Writes results/experiments/drivers/plant/dispatch_local_clock.csv (one row for each CHP site:
earlier and corrected flags and red-band and price effects; no site names) and the
"dispatch_local_clock" block of summary.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DISPATCH, ensure_out, local_clock, update_summary  # noqa: E402

from sense_energy.analysis import chp_dispatch as cd  # noqa: E402
from sense_energy.analysis import hourly_response as hr_mod  # noqa: E402
from sense_energy.analysis import weather_causal as wc  # noqa: E402


def hour_means_local(w: pd.DataFrame) -> pd.DataFrame:
    """As ``hourly_response.hour_means``, with the stored stamps read as local clock time."""
    local = local_clock(w.index)
    day = local.normalize().rename("date")
    hour = pd.Index(local.hour, name="hour")
    n = w.notna().groupby([day, hour]).sum()
    mean = w.groupby([day, hour]).mean().where(n >= hr_mod.MIN_HOUR_PERIODS)
    out = mean.stack().rename("hour_kw").rename_axis(["date", "hour", "site_code"]).reset_index()
    return out[out["hour_kw"] > 0]


def site_terms(hm: pd.DataFrame, chp: list[str], non: list[str]) -> pd.DataFrame:
    import pyfixest as pf

    terms = ("price", "red_workday")
    cols, names = cd._per_site_terms(hm, terms, chp, "c")
    is_non = hm["site_code"].isin(non).to_numpy(dtype=float)
    extra = []
    for v in terms:
        n = f"{v}__non"
        cols[n] = hm[v].to_numpy() * is_non
        extra.append((n, "no CHP (pooled)"))
    data = pd.concat(
        [hm[["fe_sd", "fe_shm", "site_code", "date_id"]], pd.DataFrame(cols, index=hm.index)],
        axis=1,
    )
    data["y"] = hm["log_kw"].to_numpy()
    hours = ((hm["date"] - hm["date"].min()).dt.days * 24 + hm["hour"]).to_numpy()
    vcov, kw = wc.site_vcov(data, lag=cd.HOURLY_LAG, time_index=hours)
    fit = pf.feols(f"y ~ {' + '.join(cols)} | fe_sd + fe_shm", data=data, vcov=vcov, vcov_kwargs=kw)
    return cd._tidy(fit, names, extra)


def run() -> dict:
    out = ensure_out()
    df = wc.panel()
    chp, non = cd.samples(df)
    prices = cd.prices_hourly()  # Elexon: true UTC converted to local time (correct)
    cd.hour_means = hour_means_local  # the only change against the earlier run
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        hm = cd.hourly_panel(df, chp + non, prices)
        hr = site_terms(hm, chp, non)
    hr.to_csv(out / "dispatch_local_clock_hourly.csv", index=False)
    dly = pd.read_csv(DISPATCH / "daily.csv")
    new = cd.classify(dly, hr, chp).drop(columns=["site_name"], errors="ignore")
    old = pd.read_csv(DISPATCH / "classification.csv").set_index("site_code")
    cols = ["heat_led", "price_following", "red_band_avoiding"]
    table = pd.DataFrame(index=new.index)
    for c in cols:
        table[f"{c}_earlier"] = old[c].reindex(new.index)
        table[f"{c}_local_clock"] = new[c]
    for c in ("red_band_vs_no_chp_pct", "red_band_vs_no_chp_se", "price_hourly_vs_no_chp_pct"):
        table[f"{c}_earlier"] = old[c].reindex(new.index)
        table[f"{c}_local_clock"] = new[c]
    table.to_csv(out / "dispatch_local_clock.csv")

    def pooled(term):
        r = hr[(hr.site_code == "no CHP (pooled)") & (hr.term == term)].iloc[0]
        return 100 * float(r.coef), 100 * float(r.se)

    summary = {
        "red_band_avoiding_earlier": int(old.red_band_avoiding.sum()),
        "red_band_avoiding_local_clock": int(new.red_band_avoiding.sum()),
        "price_following_earlier": int(old.price_following.sum()),
        "price_following_local_clock": int(new.price_following.sum()),
        "red_band_flag_changes": int(
            (table.red_band_avoiding_earlier != table.red_band_avoiding_local_clock).sum()
        ),
        "price_flag_changes": int(
            (table.price_following_earlier != table.price_following_local_clock).sum()
        ),
        "no_chp_red_band_pct_se_local_clock": pooled("red_workday"),
        "no_chp_price_pct_se_local_clock": pooled("price"),
        "red_band_effect_corr": float(
            np.corrcoef(
                table.red_band_vs_no_chp_pct_earlier, table.red_band_vs_no_chp_pct_local_clock
            )[0, 1]
        ),
    }
    update_summary("dispatch_local_clock", summary)
    print(table[[c for c in table.columns if not c.endswith("_se_earlier")]].to_string())
    print(summary)
    return summary


if __name__ == "__main__":
    run()
