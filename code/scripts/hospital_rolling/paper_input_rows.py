"""Check Tables 2 and 3 and Supplementary Table 14 against Supplementary Data 3."""

import argparse
from pathlib import Path

import pandas as pd

REVISION = (
    Path(__file__).resolve().parents[3] / "results/experiments/clinical_review/profiles/revision"
)
PANELS = {
    "3e": [
        ("LightGBM", "cpu_uni", "cpu_calendar"),
        ("TimeXer", "timexer_history", "timexer_calendar"),
        ("Chronos-2", "c2", "chronos2flag"),
        ("Chronos-3 Base", "base", "baseflag"),
        ("Chronos-3 Large", "large", "flag"),
    ],
    "5c": [
        ("LightGBM", "cpu_calendar", "cpu_control"),
        ("TimeXer", "timexer_calendar", "timexer_temperature"),
        ("Chronos-2", "chronos2flag", "chronos2temperature"),
        ("Chronos-3 Base", "baseflag", "basetemperature"),
        ("Chronos-3 Large", "flag", "temperature"),
    ],
    "5d": [
        ("LightGBM", "cpu_control", "cpu_solar"),
        ("TimeXer", "timexer_temperature", "timexer_solar"),
        ("Chronos-2", "chronos2temperature", "chronos2solar"),
        ("Chronos-3 Base", "basetemperature", "basesolar"),
        ("Chronos-3 Large", "temperature", "solar"),
    ],
    "6d": [
        ("Air pollutants", "cpu_control", "cpu_air"),
        ("Grass and birch pollen", "cpu_control", "cpu_pollen"),
        ("Trust bed returns", "cpu_control", "cpu_beds"),
        ("All three together", "cpu_control", "cpu_joint"),
        ("Earlier visits (LightGBM)", "cpu_visit", "cpu_visits"),
        ("Earlier visits (Chronos-3 Large)", "visit", "visits"),
    ],
}


def with_fitted_models(table, number):
    """Include the independently scored TimeXer and validation-selected SARIMA fits."""
    directory = REVISION.parent / "figure_agent/current/fig3_benchmark/data"
    if number == 2:
        extra = pd.read_csv(directory / "benchmark_added.csv")
        assert extra.method.value_counts().to_dict() == {"timexer_history": 32, "sarima": 32}
        key = ["method"]
    elif number == 3:
        extra = pd.read_csv(directory / "inputs_added.csv")
        assert extra.run.value_counts().to_dict() == {
            "timexer_calendar": 44,
            "timexer_temperature": 44,
            "timexer_solar": 44,
        }
        key = ["reference", "run"]
    else:
        raise ValueError(number)
    assert (extra.refresh_hours == 24).all() and (extra.levels == 103).all()
    assert extra.test_start.eq("2025-04-01").all() and extra.test_end.eq("2026-05-08").all()
    assert extra.query("service == 'All' and lead_window == 'week'").forecasts.eq(9584082).all()
    cols = ["service", "lead_window"]
    counts = ["forecasts", "sites"]
    template = table.loc[table[key[0]].eq("large"), cols + counts].drop_duplicates()
    both = extra.merge(template, on=cols, how="left", validate="many_to_one", suffixes=("", "_ref"))
    for metric in counts:
        assert both[metric].eq(both[metric + "_ref"]).all()
    result = pd.concat([table, extra[table.columns]], ignore_index=True)
    assert not result.duplicated(key + cols).any()
    return result


def rows(data, panel):
    digits = 3 if panel == "6d" else 2
    lines = []
    for name, reference, run in PANELS[panel]:
        row = data.loc[reference, run]
        visit = row.panel == "visit"
        assert row.sites == (31 if visit else 77)
        assert row.forecasts == (582157 if visit else 9584082)
        assert abs(row.crps_pct - row.reference_crps_pct - row.difference_pp) < 1e-5
        if run == "cpu_visits":
            lines.append(r"\midrule")
        diff = f"${row.difference_pp:+.{digits}f}$"
        if visit:
            assert pd.isna(row.difference_lo95) and row.blocks == 5
            ci = "---"
        else:
            assert row.blocks == 29 and pd.notna(row.difference_lo95)
            ci = f"$[{row.difference_lo95:.{digits}f}, {row.difference_hi95:.{digits}f}]$"
        lines.append(
            f"{name} & {row.reference_crps_pct:.{digits}f} & {row.crps_pct:.{digits}f} "
            f"& {diff} & {ci} & {row.sites_improved} of {row.sites}" + r"\\"
        )
    return "\n".join(lines)


def main(write=False, folder=REVISION):
    data = pd.read_csv(folder / "supplementary_data_3.csv")
    data = data.query("service == 'All' and lead_window == 'week'").set_index(
        ["reference", "run"], verify_integrity=True
    )
    files = [folder / "main.tex", folder / "supplements.tex"]
    before = {path: path.read_text() for path in files}
    after = before.copy()
    for panel in PANELS:
        start, end = f"% Scores {panel} begin\n", f"% Scores {panel} end"
        (path,) = [file for file in files if start in after[file]]
        text = after[path]
        assert text.count(start) == text.count(end) == 1
        left = text.index(start) + len(start)
        right = text.index(end, left)
        after[path] = text[:left] + rows(data, panel) + "\n" + text[right:]
    if write:
        for path in files:
            path.write_text(after[path])
    elif before != after:
        raise ValueError("Rows differ from Supplementary Data 3. Check before updating.")
    print(
        f"Verified {sum(map(len, PANELS.values()))} weekly comparisons in the article and supplement."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--folder", type=Path, default=REVISION)
    main(**vars(parser.parse_args()))
