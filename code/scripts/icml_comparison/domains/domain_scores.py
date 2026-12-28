"""Cross-model replication. Publish aggregate estimates only."""

import argparse
import numpy as np
import pandas as pd
from panels import OUT, NOTE, SOURCES, get, prepare, fit
import report
from dual_stats import boot, record, summarise

ELECTRICITY = fit.OUT
MODELS = ("bolt", "t3", "t0")


def folder(name, src):
    return ELECTRICITY if name != "bolt" and src in ("sense", "uci") else OUT


def stats(src):
    (x, _, j, g, d), (z, j2, _, g2, d2) = get(src)
    return (g.repeat(2), d.ravel()), (g2, d2)


def test_times(src, name, rows):
    # Assign all units in a time block the same weight. This avoids an
    # independence assumption between nearby sensors or linked public series.
    meta, lmeta = stats(src)
    n, l = len(meta[0]), len(lmeta[0])
    x = []
    f = []
    for arm in fit.ARMS:
        a, b, base = report.data(name, src, arm, n, l, [])
        x.append(a[:, len(fit.EPOCHS)])
        f.append(b)
    for check, when, fw in [
        ("series_and_dates", meta, lmeta),
        ("dates_only", (np.zeros(n, int), meta[1]), (np.zeros(l, int), lmeta[1])),
    ]:
        early = boot(np.concatenate(x, axis=2), when)
        fixed, alt = map(summarise, np.split(early, 2, axis=1))
        se, sm, ae, am = boot(np.concatenate(f, axis=2), fw).T
        values = {
            "gap_fixed": fixed["gap_pp"],
            "gap_alternate": alt["gap_pp"],
            "narrowing": fixed["gap_pp"] - alt["gap_pp"],
            "abs_narrowing": np.abs(fixed["gap_pp"]) - np.abs(alt["gap_pp"]),
            "difference_fixed": fixed["difference"],
            "difference_alternate": alt["difference"],
            "late_fixed": report.pct(se, sm),
            "late_alternate": report.pct(ae, am),
            "change_early": report.pct(se, ae),
            "change_update": report.pct(sm, am),
        }
        record(rows, [name, src, check], values)
        if check == "series_and_dates":
            print(
                name,
                src,
                "gap/alt/narrowing/later fixed/later alt/gain at update",
                *(
                    round(values[k][0], 2)
                    for k in (
                        "gap_fixed",
                        "gap_alternate",
                        "narrowing",
                        "late_fixed",
                        "late_alternate",
                        "change_update",
                    )
                ),
                flush=True,
            )


def run(partial):
    rows = []
    choices = []
    checks = []
    counts = []
    report.stats = stats
    for src in SOURCES:
        (x, _, j, g, d), (z, jf, _, gf, df) = prepare(src)
        counts.append(
            [
                src,
                len(np.unique(j)),
                len(np.unique(g)),
                len(j) * 2,
                len(np.unique(d)),
                len(np.unique(jf)),
                len(np.unique(gf)),
                len(jf),
                len(np.unique(df)),
            ]
        )
        for name in MODELS:
            report.OUT = folder(name, src)
            files = list(report.OUT.glob(f"{name}-{src}-*-*-*.npz"))
            if len(files) != 40:
                if partial:
                    continue
                raise RuntimeError(f"Incomplete {name}/{src}")
            report.estimates(name, src, rows, choices)
            test_times(src, name, checks)
    if not rows:
        return
    p = OUT / "progress" if partial else NOTE / "tables"
    p.mkdir(exist_ok=True, parents=True)
    stats_frame = pd.DataFrame(
        rows, columns="model source stage arm metric value lo hi min_run max_run".split()
    )
    choices = pd.DataFrame(
        choices,
        columns="model source arm repetition fold selected early_selection shared val_initial val_selected".split(),
    )
    checks = pd.DataFrame(
        checks, columns="model source weights metric value lo hi min_run max_run".split()
    )
    if not partial:
        assert len(choices) == 960 and len(checks) == 480
    assert np.isfinite(stats_frame.iloc[:, 5:].to_numpy()).all()
    assert not stats_frame.duplicated(["model", "source", "stage", "arm", "metric"]).any()
    assert np.isfinite(checks.iloc[:, 4:].to_numpy()).all()
    for col in ["value", "lo", "hi", "min_run", "max_run"]:
        expected = stats_frame[
            (stats_frame.stage == "selected")
            & (stats_frame.arm == "fixed")
            & (stats_frame.metric == "gap_pp")
        ][col]
        obs = checks[(checks.weights == "series_and_dates") & (checks.metric == "gap_fixed")][col]
        np.testing.assert_allclose(obs, expected, rtol=0, atol=1.0e-9)
    stats_frame.to_csv(p / "estimates.csv", index=False)
    choices.to_csv(p / "validation.csv", index=False)
    checks.to_csv(p / "sensitivity.csv", index=False)
    pd.DataFrame(
        counts,
        columns="source early_series early_groups early_targets early_dates later_series later_groups later_targets later_dates".split(),
    ).to_csv(p / "samples.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    run(ap.parse_args().partial)
