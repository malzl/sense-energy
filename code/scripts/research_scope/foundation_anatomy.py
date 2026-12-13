"""Replicate forecast error, procurement-battery and time-of-issue analyses."""

import sys

import pandas as pd

from sense_energy.analysis import flexibility as fx
from sense_energy.analysis import forecast_anatomy as fa
from sense_energy.analysis import forecast_heat_days as heat
from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import latent_pfn


def run(family):
    out = REPORTS_DIR / "foundation_comparison" / ("anatomy_" + family)
    out.mkdir(exist_ok=True)

    def save(label, table):
        table.to_csv(out / (label + ".csv"), index=False)

    cfg, panel = fa.poc_panel()
    a = fa.actual_long(panel)
    mean_kw = (panel.y_raw[panel.sites] * 2).mean()
    days = fa.day_table(panel, test_start=str(cfg["test_start"]))
    kinds = days[
        ["site_code", "day", "kind", "group", "switch", "step_bin", "log_shift", "big_step", "wave"]
    ]
    names = [family + v for v in ("", "_ifs", "_era5")]
    frames = {n: pd.read_parquet(fa.POC / f"forecasts_{n}.parquet") for n in names}
    f = pd.concat(frames.values(), ignore_index=True)
    sd = fa.site_day_scores(f, a).merge(kinds, on=["site_code", "day"])
    v = fa.value_site_days(f, a, mean_kw).merge(kinds, on=["site_code", "day"])
    for key in (
        ["group"],
        ["group", "kind"],
        ["group", "switch"],
        ["group", "wave"],
        ["group", "step_bin"],
    ):
        label = "_".join(key)
        save("error_" + label, fa.error_table(sd.dropna(subset=key), key))
        save("value_" + label, fa.value_table(v.dropna(subset=key), key))
    save("dispatch", fa.dispatch_table(sd, family, family + "_ifs"))
    types = fa.site_types()
    save("site_types", fa.error_table(sd.assign(site_type=sd.site_code.map(types)), ["site_type"]))
    for n in names:
        site = fa.site_errors(sd, n)
        save("site_" + n, site)
        save("size_adjusted_" + n, fa.size_adjusted(site)[0])
        save("steps_" + n, fa.step_table(sd, n))
        save("example_days_" + n, fa.example_days(frames[n], a, days))
    late = pd.concat(
        [
            pd.read_parquet(out.parent / f"{family}_issue{h}.parquet").assign(
                model=f"{family}_issue{h}"
            )
            for h in ("00", "06")
        ]
    )
    save("issue_error", fa.issue_time_table(a, kinds, late, frames[family], family))
    save("issue_value", fa.issue_value(a, mean_kw, kinds, late, frames[family], family))
    mapping = {n: (f"forecasts_{n}.parquet", None) for n in names}
    b, per = fx.forecast_value(fx.demand(), mapping)
    save("battery_quantiles", b)
    save("battery_quantiles_site", per)
    pooled, per = heat.score([*heat.MODELS, *names])
    save("heat_day_classes", pooled)
    save("heat_day_classes_site", per)
    save(
        "latent_pfn_comparison",
        latent_pfn.score(
            pd.read_parquet(latent_pfn.OUT_DIR / "forecasts.parquet"), {}, tuple(names)
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])
