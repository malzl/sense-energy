"""Plan standalone Chronos-3 aggregates from frozen inputs. No inference or cloud I/O.

Run with .venv/bin/python code/scripts/hospital_rolling/aggregate_plan.py.
Only the design and aggregate support counts are exported.
"""

import numpy as np
import pandas as pd
from dispatch import COV, DAILY, SPECS
from grid import DEST, HALF, PRIV, H, load
from periods import period_panel

OUT = DEST / "aggregates"
TIMES = {0: "16:30", 12: "22:30", 24: "04:30", 36: "10:30"}
CLOCKS = {24: (0,), 12: (0, 24), 6: (0, 12, 24, 36)}
BUNDLES = {
    "none": "Meter history",
    "flag": "History + bank holidays",
    "normal": "Holidays + typical temperature",
    "temperature": "Holidays + issued temperature",
    "solar": "Issued temperature + solar",
    "rich": "Solar + humidity, wind and rain",
    "visit": "Holidays + issued temperature",
    "visits": "Temperature + released visits",
    "stale": "Temperature + visits delayed 7 days",
}
TARGETS = [
    ("sum", 0, "Imported energy", "kWh", "sum(E)", "n × m", "Above P95"),
    ("max", 1, "Highest half-hour mean power", "kW", "2 × max(E)", "2 × m", "Above P95"),
    ("min", 2, "Lowest half-hour mean power", "kW", "2 × min(E)", "2 × m", "Below P05"),
]
PANEL_SIZE = {"Sites": 77, "Meters": 84, "Visits": 31}
FAMILIES = ("Calendar", "Elapsed", "Cumulative")


def intervals(offset):
    """0-based, half-open slices of the 384 half-hours predicted at this issue."""
    midnight = (-(33 + offset)) % 48
    for family, start in (("Calendar", midnight), ("Elapsed", 0)):
        for i in range(7):
            yield family, i + 1, start + 48 * i, start + 48 * (i + 1)
    for days in (3, 7):
        yield "Cumulative", days, 0, 48 * days


def windows():
    rows = []
    for offset, clock in TIMES.items():
        seen = set()
        for family, day, i, j in intervals(offset):
            assert 0 <= i < j <= H and (i, j) not in seen
            seen.add((i, j))
            if family == "Calendar":
                assert (33 + offset + i) % 48 == 0
            else:
                assert j <= 336
            rows.append((family, day, clock, i, j, j - i, i / 2, j / 2, j <= 336))
    return pd.DataFrame(
        rows,
        columns=[
            "window",
            "day",
            "issue_local",
            "start_index",
            "stop_exclusive",
            "slots",
            "start_h",
            "end_h",
            "within_168h",
        ],
    )


def counts(y):
    return np.vstack([np.zeros((1, y.shape[1]), int), np.isfinite(y).cumsum(axis=0)])


def eligible(c, u):
    return (
        (u[:, None] >= 336)
        & (c[u] - c[(u - 336).clip(min=0)] >= 269)
        & (c[u] > c[(u - 48).clip(min=0)])
    )


def meters(main):
    with np.load(PRIV / "nodes.npz", allow_pickle=False) as f:
        m, s = f["labels"] == "meter", f["labels"] == "site"
        y = f["y"][:, m]
        hist = f["hist"][:, m]
        links = f["s"][s]
    assert links.shape == (77, 84) and (links.sum(0) == 1).all()
    parent = links.argmax(0)
    extra = links.sum(1)[parent] > 1
    assert extra.sum() == 12 and np.unique(parent[extra]).size == 5
    np.testing.assert_array_equal(y[:, ~extra], main["y"][:, parent[~extra]])
    np.testing.assert_array_equal(hist[:, ~extra], main["hist"][:, parent[~extra]])
    i, j = main["split"][:2]
    assert np.isfinite(y[i:j]).mean(axis=0).min() >= 0.85
    scale = np.nanmean(y[i:j].astype(float), axis=0)
    assert (scale > 0).all()
    np.testing.assert_array_equal(scale[~extra], main["scale"][parent[~extra]])
    return y, extra


def support():
    """Count outcome support independently of whether a model has finished."""
    meter_y, extra = meters(load("main"))
    results = []
    for period in ("Test", "Full"):
        for panel in PANEL_SIZE:
            visit = panel == "Visits"
            a = period_panel(visit) if period == "Full" else load("visit" if visit else "main")
            lo, hi = a["split"][-2:]
            y = meter_y if panel == "Meters" else a["y"]
            assert y.shape[1] == PANEL_SIZE[panel]
            c = counts(y)
            for offset, clock in TIMES.items():
                u = a["anchors"] + offset
                assert (u % 48 == (33 + offset) % 48).all()
                ok = eligible(c, u)
                if panel != "Meters":
                    np.testing.assert_array_equal(ok, a["ok"][u])
                for family, day, i, j in intervals(offset):
                    good = (u + i >= lo) & (u + j <= hi)
                    good &= a["clock"][np.minimum(u + j - 1, hi - 1)] == a["clock"][u - 1]
                    v = u[good]
                    assert (a["utc"][v + j - 1] - a["utc"][v] == (j - 1) * HALF).all()
                    valid = ok[good] & (c[v + j] - c[v + i] == j - i)
                    for name, mask in [(panel, slice(None))] + (
                        [("Additional meters", extra)] if panel == "Meters" else []
                    ):
                        take = valid[:, mask]
                        results.append(
                            (
                                period,
                                name,
                                family,
                                day,
                                clock,
                                len(u),
                                len(v),
                                int(take.any(0).sum()),
                                int(take.sum()),
                            )
                        )
    return pd.DataFrame(
        results,
        columns=[
            "period",
            "panel",
            "window",
            "day",
            "issue_local",
            "issues",
            "time_eligible",
            "units_with_data",
            "eligible_cases",
        ],
    )


def schedules(frame):
    out = []
    for h, offsets in CLOCKS.items():
        x = frame[frame.issue_local.isin([TIMES[z] for z in offsets])]
        v = x.groupby(["period", "panel", "window", "day"], as_index=False)[
            ["issues", "eligible_cases"]
        ].sum()
        v.insert(3, "refresh_h", h)
        out.append(v)
    df = pd.concat(out, ignore_index=True)
    daily = df[(df.period == "Test") & (df.window == "Calendar")]
    check = daily.groupby(["panel", "refresh_h"]).eligible_cases.sum()
    for name, totals in {
        "Sites": (186316, 371190, 742412),
        "Meters": (205300, 409016, 818069),
        "Additional meters": (29962, 59702, 119406),
        "Visits": (11888, 23562, 47124),
    }.items():
        assert tuple(check[name, h] for h in CLOCKS) == totals
    return df


def design():
    records = []

    def add(panel, period, window, method, key, bundle, levels, work, stage):
        records.append(
            dict(
                stage=stage,
                panel=panel,
                period=period,
                window=window,
                method=method,
                inputs=BUNDLES[bundle],
                config=key,
                levels=levels,
                refresh_hours="24 / 12 / 6",
                windows=2 if window == "Cumulative" else 7,
                targets="sum / max / min",
                work=work,
            )
        )

    for panel in PANEL_SIZE:
        visit = panel == "Visits"
        for key in DAILY:
            family, ctx, kind, grp = SPECS[key]
            if (key in COV) != visit or family == "chronos2" or key == "medium":
                continue
            assert grp == "local" and ctx == 32768
            model = "Chronos-3 " + family.title()
            for window in FAMILIES:
                reuse = window == "Calendar"
                if reuse:
                    work = "Use site queue" if panel != "Meters" else "Reuse 72, infer 12"
                else:
                    work = (
                        "New site masks"
                        if panel != "Meters"
                        else "Reuse 72 new site runs, infer 12"
                    )
                stage = ("3" if visit else "1") if reuse else "4"
                add(panel, "Test", window, model, key, kind, 103, work, stage)
                add(
                    panel,
                    "Test",
                    window,
                    model + " profile median",
                    key,
                    kind,
                    1,
                    "Point check from profile",
                    "2" if stage == "1" else stage,
                )
                full_work = "Use full-history queue" if work == "Use site queue" else work
                add(panel, "Full", window, model, key, kind, 103, full_work, "5")
        if visit:
            for window in FAMILIES:
                for kind in COV:
                    add(
                        panel,
                        "Test",
                        window,
                        "Direct LightGBM",
                        "direct_" + kind,
                        kind,
                        103,
                        "Fit per unit",
                        "3" if window == "Calendar" else "4",
                    )
            continue
        for window in FAMILIES:
            for method, key, n in [
                ("Weekly persistence", "lag", 1),
                ("Eight-week weighted mean", "ewma", 1),
                ("Same weekday distribution", "empirical", 19),
                ("Seasonal autoregression", "ar", 103),
            ]:
                add(
                    panel,
                    "Test",
                    window,
                    method,
                    key,
                    "none",
                    n,
                    "Local reference",
                    "2" if window == "Calendar" else "4",
                )
            for kind in ("none", "flag", "normal", "temperature", "solar", "rich"):
                add(
                    panel,
                    "Test",
                    window,
                    "Direct LightGBM",
                    "direct_" + kind,
                    kind,
                    103,
                    "Fit per unit",
                    "2" if window == "Calendar" else "4",
                )
            if window != "Cumulative":
                for family, n in (
                    ("Chronos-3 Large", 103),
                    ("Chronos-3 Base", 103),
                    ("Chronos-2", 21),
                ):
                    add(
                        panel,
                        "Test",
                        window,
                        family + " on daily series",
                        "daily_" + family.split()[-1].lower(),
                        "none",
                        n,
                        "New daily-series forecast",
                        "2" if window == "Calendar" else "4",
                    )
        add(
            panel,
            "Test",
            "Calendar",
            "Chronos-3 Large to midnight",
            "midnight",
            "none",
            103,
            "Match daily information cutoff",
            "2",
        )
    df = pd.DataFrame(records)
    df["panel"] = pd.Categorical(df.panel, list(PANEL_SIZE), ordered=True)
    df["window"] = pd.Categorical(df.window, list(FAMILIES), ordered=True)
    df = df.sort_values(["stage", "panel", "window"], kind="stable").reset_index(drop=True)
    assert not df.duplicated(["panel", "period", "window", "method", "config"]).any()
    assert df.stage.eq("1").sum() == 20
    direct = df[df.method.isin(["Chronos-3 Large", "Chronos-3 Base"])]
    assert (direct.groupby(["panel", "config"], observed=True).size() == 6).all()
    assert len(direct) == 23 * 6 and direct.levels.eq(103).all()
    df.insert(0, "id", [f"A{i:03}" for i in range(1, len(df) + 1)])
    return df


def tables():
    by_issue = support()
    return {
        "Matrix": design(),
        "Targets": pd.DataFrame(
            TARGETS,
            columns=["target", "head_index", "quantity", "units", "from_readings", "scale", "tail"],
        ),
        "Windows": windows(),
        "Support": schedules(by_issue),
        "By issue": by_issue,
    }


if __name__ == "__main__":
    from aggregate_book import workbook

    frames = tables()
    OUT.mkdir(exist_ok=True)
    for name, df in frames.items():
        df.to_csv(OUT / (name.lower().replace(" ", "_") + ".csv"), index=False)
        print(name, len(df))
    workbook(frames, OUT / "experiment_matrix.xlsx")
