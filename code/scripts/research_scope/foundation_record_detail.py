"""Apply the original online intervals, special-day rules and matched weather controls."""

import sys

import pandas as pd

from sense_energy.analysis import forecast_anatomy as fa
from sense_energy.analysis import forecast_extensions as ext
from sense_energy.analysis import forecast_range as intervals
from sense_energy.analysis import forecast_record as fr
from sense_energy.analysis import special_days
from sense_energy.config import REPORTS_DIR


def run(name, part="record"):
    parent = REPORTS_DIR / "foundation_comparison"
    out = parent / ("detail_" + name)
    out.mkdir(exist_ok=True)

    def save(tag, df):
        df.to_csv(out / f"{tag}.csv", index=False)

    cfg, panel = fa.poc_panel()
    f = pd.read_parquet(parent / f"record_{name}.parquet")
    plant = ext.plant_sites(panel)
    if part == "record":
        c = intervals.cube(f, panel)
        flags = fr.event_flags(panel, "catalogue")
        for fn, args in (
            (intervals.coverage, (c, plant, flags)),
            (intervals.spread, (c,)),
            (intervals.learning_rates, (c,)),
            (intervals.reliability, (c, plant)),
            (intervals.season_hour, (c,)),
            (intervals.by_site, (c,)),
            (intervals.over_time, (c, plant)),
        ):
            save("interval_" + fn.__name__, fn(*args))
        del c
        record = ext.site_days(f, panel)
        days = special_days.special_site_days(f, panel, name)
        groups = pd.Series({s: ext.PLANT if s in plant else ext.PLAIN for s in panel.sites})
        save("special_score", special_days.score_table(days, groups))
        save("special_by_name", special_days.by_name(days))
        save("special_all", special_days.overall_effect(days, record))
        save("special_classes", special_days.day_classes(days, record))
        kinds = fa.day_table(panel, test_start=str(cfg["test_start"]))[
            ["site_code", "day", "group", "wave", "step_bin", "kind"]
        ]
        actual = fa.actual_long(panel)
        sd = fa.site_day_scores(f, actual).merge(kinds, on=["site_code", "day"])
        v = fa.value_site_days(f, actual, (2 * panel.y_raw[panel.sites]).mean()).merge(
            kinds, on=["site_code", "day"]
        )
        for tag, frame, fn in (
            ("error", sd, fa.wave_matched),
            ("battery", v, fa.wave_matched_value),
        ):
            save(
                "wave_matched_" + tag,
                pd.concat([fn(frame, w) for w in fa.WAVES[:2]], ignore_index=True),
            )
        save(
            "wave_excess",
            pd.DataFrame([{"wave": w, "excess_pct": fa.wave_excess(sd, w)} for w in fa.WAVES[:2]]),
        )
        save("daily_steps", fa.step_table(sd, name))
        save("daily_kinds", fa.error_table(sd, ["group", "kind"]))
        save("daily_kinds_value", fa.value_table(v, ["group", "kind"]))
        if name.endswith("_ifs"):
            cols = ["site_code", "target", "model", "point"]
            gbm = pd.read_parquet(ext.ROLLING_FILE, columns=cols)
            targets = pd.DatetimeIndex(gbm.target.unique())
            frames = [gbm, f.loc[f.target.isin(targets), cols], fr.naive_forecast(panel, targets)]
            sd = ext.site_days(pd.concat(frames, ignore_index=True), panel)
            plant_mask = sd.site_code.isin(plant)
            groups = {
                "all": pd.Series(True, index=sd.index),
                ext.PLANT: plant_mask,
                ext.PLAIN: ~plant_mask,
            }
            groups.update({str(y): sd.day.dt.year.eq(y) for y in sorted(sd.day.dt.year.unique())})
            quarter = ext.quarter_label(sd.day)
            pairs = [(name, "lightgbm_quarterly"), (name, "lightgbm_once")]
            save("retrain_quarters", ext.errors(sd, {q: quarter.eq(q) for q in quarter.unique()}))
            save("retrain_errors", ext.errors(sd, groups))
            save("retrain_differences", ext.differences(sd, pairs, groups))
            save("retrain_sites", ext.site_differences(ext.site_table(sd), pairs))
    elif part == "split":
        family = name.removesuffix("_ifs")
        split = pd.read_parquet(parent / f"{family}_full_split_weather.parquet")
        base = pd.read_parquet(parent / f"record_{family}_none.parquet")
        targets = split.target.unique()
        sd = ext.site_days(
            pd.concat(
                [split, f[f.target.isin(targets)], base[base.target.isin(targets)]],
                ignore_index=True,
            ),
            panel,
        )
        m, plant_mask = sd.day.dt.month, sd.site_code.isin(plant)
        g = {
            "all": pd.Series(True, index=sd.index),
            "summer": m.isin([6, 7, 8]),
            "winter": m.isin([12, 1, 2]),
            ext.PLANT: plant_mask,
            ext.PLAIN: ~plant_mask,
        }
        save("split_errors", ext.errors(sd, g))
        save(
            "split_differences",
            ext.differences(sd, [("split", name), ("fc_only", name), ("split", "fc_only")], g),
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
